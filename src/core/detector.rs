use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::core::alpha_map::{compute_sobel, AlphaMap};
use crate::core::blender::unblend_roi_luma;
use crate::core::geometry::WatermarkRegion;

/// Default minimum confidence required to treat a region as containing a watermark.
pub const DEFAULT_DETECTION_THRESHOLD: f32 = 0.25;

/// Detailed correlation metrics explaining why a watermark was detected or skipped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectionReport {
    pub detected: bool,
    pub confidence: f32,
    pub spatial_ncc: f32,
    pub gradient_mag_ncc: f32,
    pub directional_align_before: f32,
    pub directional_align_after: f32,
    pub region: WatermarkRegion,
}

/// Extracts normalized Rec.601 luminance `[0.0, 1.0]` for the ROI.
pub(crate) fn extract_roi_luma(img: &RgbaImage, region: WatermarkRegion) -> Vec<f32> {
    let w = region.width as usize;
    let h = region.height as usize;
    let mut out = Vec::with_capacity(w * h);
    for dy in 0..region.height {
        let py = region.y + dy;
        for dx in 0..region.width {
            let px = region.x + dx;
            let p = img.get_pixel(px, py);
            let y = (0.299 * (p[0] as f32) + 0.587 * (p[1] as f32) + 0.114 * (p[2] as f32)) / 255.0;
            out.push(y);
        }
    }
    out
}

/// Computes Pearson Normalized Cross-Correlation (NCC) in `[-1.0, 1.0]`.
pub(crate) fn pearson_ncc(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let n = a.len() as f64;
    let mean_a = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mean_b = b.iter().map(|&v| v as f64).sum::<f64>() / n;

    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let xa = (va as f64) - mean_a;
        let xb = (vb as f64) - mean_b;
        num += xa * xb;
        da2 += xa * xa;
        db2 += xb * xb;
    }

    let denom = (da2 * db2).sqrt();
    if denom < 1e-9 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Computes signed cosine alignment between the Sobel gradient of `luma` and the
/// template gradient of `map` shifted by `(offset_x, offset_y)`.
///
/// Positive values indicate a bright sparkle silhouette matching the template;
/// zero indicates no sparkle edge; negative values indicate over-subtraction.
pub(crate) fn directional_gradient_alignment(
    luma: &[f32],
    width: u32,
    height: u32,
    map: &AlphaMap,
    offset_x: f32,
    offset_y: f32,
) -> f32 {
    let (gx, gy, _) = compute_sobel(luma, width, height);
    let w = width as usize;
    let h = height as usize;

    let exact_zero = offset_x == 0.0 && offset_y == 0.0;
    let mut dot = 0.0f64;
    let mut norm_img = 0.0f64;
    let mut norm_map = 0.0f64;

    for y in 1..(h.saturating_sub(1)) {
        for x in 1..(w.saturating_sub(1)) {
            let idx = y * w + x;
            let (mgx, mgy) = if exact_zero {
                (map.grad_x[idx] as f64, map.grad_y[idx] as f64)
            } else {
                let (sx, sy) = map.sample_grad_bilinear((x as f32) - offset_x, (y as f32) - offset_y);
                (sx as f64, sy as f64)
            };

            // Restrict alignment energy to the active sparkle contour band so unrelated
            // background texture outside the logo silhouette does not dilute the score.
            let m2 = mgx * mgx + mgy * mgy;
            if m2 < 1e-4 {
                continue;
            }

            let igx = gx[idx] as f64;
            let igy = gy[idx] as f64;
            dot += igx * mgx + igy * mgy;
            norm_img += igx * igx + igy * igy;
            norm_map += m2;
        }
    }

    let denom = (norm_img * norm_map).sqrt();
    if denom < 1e-9 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Evaluates whether the candidate region contains a Gemini / Nano Banana sparkle watermark.
pub fn detect_watermark(
    img: &RgbaImage,
    region: WatermarkRegion,
    map: &AlphaMap,
    threshold: f32,
    noise_floor: f32,
) -> DetectionReport {
    let luma_before = extract_roi_luma(img, region);
    let (_, _, mag_before) = compute_sobel(&luma_before, region.width, region.height);

    let spatial_ncc = pearson_ncc(&luma_before, &map.values);
    let gradient_mag_ncc = pearson_ncc(&mag_before, &map.grad_mag);
    let align_before =
        directional_gradient_alignment(&luma_before, region.width, region.height, map, 0.0, 0.0);

    let luma_after = unblend_roi_luma(img, region, map, 0.0, 0.0, 1.0, noise_floor);
    let align_after =
        directional_gradient_alignment(&luma_after, region.width, region.height, map, 0.0, 0.0);

    // Combine directional gradient alignment (most discriminative against flat/textured backgrounds),
    // edge-magnitude correlation, and spatial intensity correlation.
    let raw_confidence = 0.55 * align_before.max(0.0)
        + 0.25 * gradient_mag_ncc.max(0.0)
        + 0.20 * spatial_ncc.max(0.0);

    // Anti-hallucination guard: subtracting a real watermark must reduce the sparkle edge
    // rather than carving an equally strong or stronger dark inverse star.
    let reduces_edge = align_before > 0.08 && align_after.abs() < (align_before.abs() + 0.05);
    let confidence = if reduces_edge {
        raw_confidence
    } else {
        raw_confidence * 0.25
    };

    DetectionReport {
        detected: reduces_edge && confidence >= threshold,
        confidence,
        spatial_ncc,
        gradient_mag_ncc,
        directional_align_before: align_before,
        directional_align_after: align_after,
        region,
    }
}
