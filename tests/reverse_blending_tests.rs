use std::io::Cursor;
use std::sync::atomic::AtomicBool;

use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageBuffer, Rgba, RgbaImage};
use tempfile::TempDir;

use nano_unmark::core::alpha_map::{AlphaMap, DEFAULT_ALPHA_NOISE_FLOOR};
use nano_unmark::core::blender::{apply_watermark, build_diff_heatmap};
use nano_unmark::core::geometry::{resolve_default_region, WatermarkSize};
use nano_unmark::core::{RemovalConfig, RemovalMode, RemovalStatus, WatermarkEngine};
use nano_unmark::io::{
    collect_image_files, process_batch_parallel, save_image_atomic, BatchOptions, OutputFormat,
};

fn make_gradient_and_texture_image(w: u32, h: u32) -> RgbaImage {
    ImageBuffer::from_fn(w, h, |x, y| {
        let r = ((x * 220) / w.max(1) + ((x ^ y) & 15)) as u8;
        let g = ((y * 210) / h.max(1) + ((x.wrapping_mul(3) + y) % 19)) as u8;
        let b = ((((x + y) * 180) / (w + h).max(1)) + ((x & 7) * 2)) as u8;
        Rgba([r.min(240), g.min(240), b.min(240), 255])
    })
}

fn make_checkerboard_image(w: u32, h: u32) -> RgbaImage {
    ImageBuffer::from_fn(w, h, |x, y| {
        let tile = ((x / 8) + (y / 8)) % 2;
        if tile == 0 {
            Rgba([38, 62, 110, 255])
        } else {
            Rgba([198, 174, 130, 255])
        }
    })
}

fn compute_roi_psnr_and_max_err(
    orig: &RgbaImage,
    restored: &RgbaImage,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
) -> (f64, u8) {
    let mut sq_sum = 0.0f64;
    let mut max_err = 0u8;
    let mut count = 0u64;

    for dy in 0..h {
        for dx in 0..w {
            let a = orig.get_pixel(x0 + dx, y0 + dy);
            let b = restored.get_pixel(x0 + dx, y0 + dy);
            for c in 0..3 {
                let diff = (a[c] as i32 - b[c] as i32).unsigned_abs() as u8;
                if diff > max_err {
                    max_err = diff;
                }
                sq_sum += (diff as f64) * (diff as f64);
                count += 1;
            }
        }
    }

    let mse = sq_sum / (count.max(1) as f64);
    let psnr = if mse <= 1e-12 {
        99.9
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    };
    (psnr, max_err)
}

#[test]
fn embedded_maps_load_with_clean_background_noise_floor() {
    let m48 = AlphaMap::embedded_48().expect("embedded 48x48 map should load");
    let m96 = AlphaMap::embedded_96().expect("embedded 96x96 map should load");

    assert_eq!((m48.width, m48.height), (48, 48));
    assert_eq!((m96.width, m96.height), (96, 96));

    // Outer corners of both denoised maps must be strictly 0.0 so background pixels stay bit-exact.
    assert_eq!(m48.get(0, 0), 0.0);
    assert_eq!(m48.get(47, 47), 0.0);
    assert_eq!(m96.get(0, 0), 0.0);
    assert_eq!(m96.get(95, 95), 0.0);

    // Center of the four-point sparkle has ~50% alpha.
    assert!(m48.get(24, 24) > 0.45 && m48.get(24, 24) < 0.56);
    assert!(m96.get(48, 48) > 0.45 && m96.get(48, 48) < 0.56);
}

#[test]
fn lossless_roundtrip_48px_and_96px_recovers_exact_pixels() {
    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let cases = [
        (1024u32, 1024u32, WatermarkSize::Small48),
        (1408u32, 768u32, WatermarkSize::Small48),
        (1536u32, 1536u32, WatermarkSize::Large96),
    ];

    for (w, h, expected_size) in cases {
        for orig in [
            make_gradient_and_texture_image(w, h),
            make_checkerboard_image(w, h),
        ] {
            let region = resolve_default_region(w, h).expect("region must fit");
            assert_eq!(region.size_kind, expected_size);

            let map = engine.map_for_size(expected_size);
            let mut marked = orig.clone();
            apply_watermark(&mut marked, region, map, 0.0, 0.0, 1.0);

            let out = engine
                .process_image(&marked, &RemovalConfig::default())
                .expect("process_image should succeed");

            assert_eq!(out.status, RemovalStatus::Removed);
            let det = out.detection.expect("detection report should exist");
            assert!(det.detected);
            assert!(
                det.confidence > 0.30,
                "expected clear detection confidence > 0.30 even on high-contrast checkerboard, got {}",
                det.confidence
            );

            let (psnr, max_err) = compute_roi_psnr_and_max_err(
                &orig,
                &out.image,
                region.x,
                region.y,
                region.width,
                region.height,
            );
            assert!(
                max_err <= 2,
                "lossless roundtrip {w}x{h} max_err={max_err}, psnr={psnr:.2}"
            );
            assert!(
                psnr >= 50.0,
                "lossless roundtrip {w}x{h} expected PSNR >= 50 dB, got {psnr:.2}"
            );

            // Verify pixels outside the watermark ROI are bit-for-bit untouched.
            assert_eq!(orig.get_pixel(0, 0), out.image.get_pixel(0, 0));
            assert_eq!(
                orig.get_pixel(w - 1, h - 1),
                out.image.get_pixel(w - 1, h - 1)
            );
        }
    }
}

#[test]
fn clean_images_are_skipped_without_modification() {
    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let clean_images = [
        make_gradient_and_texture_image(1024, 1024),
        make_checkerboard_image(1536, 1536),
        ImageBuffer::from_pixel(1024, 1024, Rgba([40, 40, 40, 255])),
        ImageBuffer::from_pixel(1024, 1024, Rgba([235, 235, 235, 255])),
    ];

    for clean in clean_images {
        let out = engine
            .process_image(&clean, &RemovalConfig::default())
            .unwrap();
        assert_eq!(
            out.status,
            RemovalStatus::SkippedNoWatermark,
            "false positive detected: {:?}",
            out.detection
        );
        assert_eq!(clean.as_raw(), out.image.as_raw());
    }
}

#[test]
fn adaptive_mode_improves_shifted_and_jpeg_compressed_watermarks() {
    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let orig = make_gradient_and_texture_image(1024, 1024);
    let region = resolve_default_region(1024, 1024).unwrap();
    let map = engine.map_for_size(region.size_kind);

    // Simulate slightly shifted & attenuated watermark followed by JPEG quality-85 recompression.
    let mut marked = orig.clone();
    apply_watermark(&mut marked, region, map, 1.0, -0.5, 0.90);

    let mut jpeg_bytes = Vec::new();
    {
        let rgb = DynamicImage::ImageRgba8(marked).to_rgb8();
        let mut enc = JpegEncoder::new_with_quality(Cursor::new(&mut jpeg_bytes), 85);
        enc.encode_image(&rgb).unwrap();
    }
    let jpeg_loaded = image::load_from_memory(&jpeg_bytes).unwrap().to_rgba8();

    let exact_cfg = RemovalConfig {
        mode: RemovalMode::Exact,
        force: true,
        ..Default::default()
    };
    let adaptive_cfg = RemovalConfig {
        mode: RemovalMode::Adaptive,
        force: true,
        ..Default::default()
    };

    let out_exact = engine.process_image(&jpeg_loaded, &exact_cfg).unwrap();
    let out_adaptive = engine.process_image(&jpeg_loaded, &adaptive_cfg).unwrap();

    let (psnr_exact, _) = compute_roi_psnr_and_max_err(
        &orig,
        &out_exact.image,
        region.x,
        region.y,
        region.width,
        region.height,
    );
    let (psnr_adaptive, _) = compute_roi_psnr_and_max_err(
        &orig,
        &out_adaptive.image,
        region.x,
        region.y,
        region.width,
        region.height,
    );

    assert!(
        out_adaptive.params.refinement_applied,
        "adaptive mode should engage on shifted+compressed watermark"
    );
    assert!(
        psnr_adaptive > psnr_exact + 2.0,
        "expected adaptive PSNR ({psnr_adaptive:.2}) to beat exact ({psnr_exact:.2}) by > 2 dB"
    );
}

#[test]
fn calibration_from_black_sample_reconstructs_alpha_map() {
    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let region = resolve_default_region(1024, 1024).unwrap();
    let map_48 = engine.map_for_size(WatermarkSize::Small48);

    let mut black_sample: RgbaImage = ImageBuffer::from_pixel(1024, 1024, Rgba([0, 0, 0, 255]));
    apply_watermark(&mut black_sample, region, map_48, 0.0, 0.0, 1.0);

    let (calibrated, extracted_region) = AlphaMap::calibrate_from_black_sample(
        &DynamicImage::ImageRgba8(black_sample),
        None,
        None,
    )
    .expect("calibration must succeed");

    assert_eq!(extracted_region, region);
    assert_eq!((calibrated.width, calibrated.height), (48, 48));

    let mut max_diff = 0.0f32;
    for (a, b) in map_48.values.iter().zip(calibrated.values.iter()) {
        let d = (a - b).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    assert!(
        max_diff <= (1.5 / 255.0),
        "calibrated alpha map diverged by {max_diff}"
    );
}

#[test]
fn diff_heatmap_highlights_only_changed_region() {
    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let orig = make_gradient_and_texture_image(512, 512);
    let region = resolve_default_region(512, 512).unwrap();
    let map = engine.map_for_size(region.size_kind);

    let mut marked = orig.clone();
    apply_watermark(&mut marked, region, map, 0.0, 0.0, 1.0);

    let diff = build_diff_heatmap(&marked, &orig, 6.0);
    // Top-left corner is untouched -> dark base pixel.
    assert_eq!(*diff.get_pixel(0, 0), Rgba([10, 12, 18, 255]));
    // Center of sparkle is visibly highlighted.
    let center_px = diff.get_pixel(region.x + 24, region.y + 24);
    assert!(center_px[0] > 100 || center_px[1] > 100 || center_px[2] > 100);
}

#[test]
fn atomic_save_and_parallel_batch_processing() {
    let dir = TempDir::new().unwrap();
    let in_dir = dir.path().join("input");
    let sub_dir = in_dir.join("nested");
    let out_dir = dir.path().join("output");
    std::fs::create_dir_all(&sub_dir).unwrap();

    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let region = resolve_default_region(512, 512).unwrap();
    let map = engine.map_for_size(region.size_kind);

    let orig = make_gradient_and_texture_image(512, 512);
    let mut marked = orig.clone();
    apply_watermark(&mut marked, region, map, 0.0, 0.0, 1.0);

    let f_marked = in_dir.join("sample_marked.png");
    let f_clean = sub_dir.join("sample_clean.png");
    save_image_atomic(&marked, &f_marked, OutputFormat::Png).unwrap();
    save_image_atomic(&orig, &f_clean, OutputFormat::Png).unwrap();

    let files = collect_image_files(std::slice::from_ref(&in_dir), true);
    assert_eq!(files.len(), 2);

    let batch_opts = BatchOptions {
        output_dir: Some(out_dir.clone()),
        recursive: true,
        format: OutputFormat::Png,
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    let summary = process_batch_parallel(
        &engine,
        &files,
        Some(in_dir.as_path()),
        &RemovalConfig {
            alpha_noise_floor: DEFAULT_ALPHA_NOISE_FLOOR,
            ..Default::default()
        },
        &batch_opts,
        &cancel,
        |_| {},
    );

    assert_eq!(summary.total, 2);
    assert_eq!(summary.removed, 1);
    assert_eq!(summary.skipped, 1);
    assert_eq!(summary.errors, 0);
    assert!(out_dir.join("sample_marked.png").exists());
    assert!(!out_dir.join("nested").join("sample_clean.png").exists());

    // Verify atomic in-place overwrite works safely on existing file.
    save_image_atomic(&orig, &f_marked, OutputFormat::Png).unwrap();
    assert!(f_marked.exists());
}

#[test]
fn cli_remove_detect_calibrate_end_to_end() {
    use std::process::Command;

    let exe = env!("CARGO_BIN_EXE_nano-unmark");
    let dir = TempDir::new().unwrap();

    let engine = WatermarkEngine::with_embedded_maps().unwrap();
    let region = resolve_default_region(1024, 1024).unwrap();
    let map = engine.map_for_size(WatermarkSize::Small48);

    let orig = make_gradient_and_texture_image(1024, 1024);
    let mut marked = orig.clone();
    apply_watermark(&mut marked, region, map, 0.0, 0.0, 1.0);

    let marked_path = dir.path().join("marked.png");
    let restored_path = dir.path().join("restored.png");
    save_image_atomic(&marked, &marked_path, OutputFormat::Png).unwrap();

    // 1. CLI detect --json
    let detect_out = Command::new(exe)
        .args(["detect", marked_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run detect");
    assert!(detect_out.status.success());
    let detect_json: serde_json::Value =
        serde_json::from_slice(&detect_out.stdout).expect("valid detect json");
    assert_eq!(detect_json[0]["report"]["detected"], true);

    // 2. CLI remove -o restored.png --json
    let remove_out = Command::new(exe)
        .args([
            "remove",
            marked_path.to_str().unwrap(),
            "-o",
            restored_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run remove");
    assert!(remove_out.status.success());
    let remove_json: serde_json::Value =
        serde_json::from_slice(&remove_out.stdout).expect("valid remove json");
    assert_eq!(remove_json["removed"], 1);
    assert!(restored_path.exists());

    let restored_img = image::open(&restored_path).unwrap().to_rgba8();
    let (psnr, max_err) = compute_roi_psnr_and_max_err(
        &orig,
        &restored_img,
        region.x,
        region.y,
        region.width,
        region.height,
    );
    assert!(max_err <= 2, "CLI restored max_err={max_err}");
    assert!(psnr >= 50.0, "CLI restored psnr={psnr:.2}");

    // 3. CLI calibrate
    let mut black_sample: RgbaImage = ImageBuffer::from_pixel(1024, 1024, Rgba([0, 0, 0, 255]));
    apply_watermark(&mut black_sample, region, map, 0.0, 0.0, 1.0);
    let sample_path = dir.path().join("black_sample.png");
    let cal_out_path = dir.path().join("calibrated_48.png");
    save_image_atomic(&black_sample, &sample_path, OutputFormat::Png).unwrap();

    let cal_out = Command::new(exe)
        .args([
            "calibrate",
            sample_path.to_str().unwrap(),
            "-o",
            cal_out_path.to_str().unwrap(),
        ])
        .output()
        .expect("run calibrate");
    assert!(cal_out.status.success());
    assert!(cal_out_path.exists());
}
