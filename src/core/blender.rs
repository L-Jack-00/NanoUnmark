use image::{ImageBuffer, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::core::alpha_map::{AlphaMap, MAX_ALPHA};
use crate::core::detector::{directional_gradient_alignment, extract_roi_luma};
use crate::core::geometry::WatermarkRegion;

/// Adaptive alignment and gain parameters resolved for a single image.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RefinedParams {
    pub offset_x: f32,
    pub offset_y: f32,
    pub alpha_gain: f32,
    pub residual_alignment: f32,
    pub refinement_applied: bool,
}

impl Default for RefinedParams {
    fn default() -> Self {
        Self {
            offset_x: 0.0,
            offset_y: 0.0,
            alpha_gain: 1.0,
            residual_alignment: 0.0,
            refinement_applied: false,
        }
    }
}

/// Applies forward alpha compositing (`C_out = a * L + (1 - a) * C_orig`) to an image.
/// Used by unit tests and round-trip verification suites.
pub fn apply_watermark(
    img: &mut RgbaImage,
    region: WatermarkRegion,
    map: &AlphaMap,
    offset_x: f32,
    offset_y: f32,
    gain: f32,
) {
    let exact_zero = offset_x == 0.0 && offset_y == 0.0;
    for dy in 0..region.height {
        let py = region.y + dy;
        for dx in 0..region.width {
            let px = region.x + dx;
            let raw_alpha = if exact_zero {
                map.values[(dy as usize) * (map.width as usize) + (dx as usize)]
            } else {
                map.sample_bilinear((dx as f32) - offset_x, (dy as f32) - offset_y)
            };
            let alpha = (raw_alpha * gain).clamp(0.0, MAX_ALPHA) as f64;
            if alpha <= 0.0 {
                continue;
            }
            let pixel = img.get_pixel_mut(px, py);
            for c in 0..3 {
                let orig = pixel[c] as f64;
                let logo = map.logo_rgb[c] as f64;
                let marked = alpha * logo + (1.0 - alpha) * orig;
                pixel[c] = marked.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Computes unblended normalized luminance `[0.0, 1.0]` for an ROI without modifying the source image.
pub(crate) fn unblend_roi_luma(
    img: &RgbaImage,
    region: WatermarkRegion,
    map: &AlphaMap,
    offset_x: f32,
    offset_y: f32,
    gain: f32,
    noise_floor: f32,
) -> Vec<f32> {
    let w = region.width as usize;
    let h = region.height as usize;
    let mut out = Vec::with_capacity(w * h);
    let exact_zero = offset_x == 0.0 && offset_y == 0.0;

    for dy in 0..region.height {
        let py = region.y + dy;
        for dx in 0..region.width {
            let px = region.x + dx;
            let p = img.get_pixel(px, py);

            let raw_alpha = if exact_zero {
                map.values[(dy as usize) * (map.width as usize) + (dx as usize)]
            } else {
                map.sample_bilinear((dx as f32) - offset_x, (dy as f32) - offset_y)
            };

            let alpha = (raw_alpha * gain).clamp(0.0, MAX_ALPHA);
            let rgb = if alpha < noise_floor {
                [p[0] as f64, p[1] as f64, p[2] as f64]
            } else {
                let a = alpha as f64;
                let inv = 1.0 / (1.0 - a);
                [
                    (((p[0] as f64) - a * (map.logo_rgb[0] as f64)) * inv).clamp(0.0, 255.0),
                    (((p[1] as f64) - a * (map.logo_rgb[1] as f64)) * inv).clamp(0.0, 255.0),
                    (((p[2] as f64) - a * (map.logo_rgb[2] as f64)) * inv).clamp(0.0, 255.0),
                ]
            };

            let y = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0;
            out.push(y as f32);
        }
    }

    out
}

/// Applies exact mathematical reverse alpha blending in-place on `img`.
///
/// Formula per RGB channel:
/// `C_orig = clamp(round((C_marked - alpha * L) / (1 - alpha)), 0, 255)`
///
/// Pixels where `alpha < noise_floor` and the image's own alpha channel are preserved bit-for-bit.
pub fn remove_watermark_in_place(
    img: &mut RgbaImage,
    region: WatermarkRegion,
    map: &AlphaMap,
    offset_x: f32,
    offset_y: f32,
    gain: f32,
    noise_floor: f32,
) {
    let exact_zero = offset_x == 0.0 && offset_y == 0.0;

    for dy in 0..region.height {
        let py = region.y + dy;
        for dx in 0..region.width {
            let px = region.x + dx;
            let raw_alpha = if exact_zero {
                map.values[(dy as usize) * (map.width as usize) + (dx as usize)]
            } else {
                map.sample_bilinear((dx as f32) - offset_x, (dy as f32) - offset_y)
            };

            let alpha = (raw_alpha * gain).clamp(0.0, MAX_ALPHA);
            if alpha < noise_floor {
                continue;
            }

            let a = alpha as f64;
            let inv_one_minus = 1.0 / (1.0 - a);
            let pixel = img.get_pixel_mut(px, py);

            for c in 0..3 {
                let marked = pixel[c] as f64;
                let logo = map.logo_rgb[c] as f64;
                let restored = (marked - a * logo) * inv_one_minus;
                pixel[c] = restored.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Finds optimal subpixel alignment `(offset_x, offset_y)` and alpha gain `g` for compressed
/// or slightly shifted images while leaving exact lossless PNGs at `(0.0, 0.0, 1.0)`.
pub fn refine_adaptive_params(
    img: &RgbaImage,
    region: WatermarkRegion,
    map: &AlphaMap,
    noise_floor: f32,
) -> RefinedParams {
    let luma_before = extract_roi_luma(img, region);
    let base_before_align =
        directional_gradient_alignment(&luma_before, region.width, region.height, map, 0.0, 0.0);

    // Evaluate baseline exact removal at (0, 0, gain = 1.0).
    let base_after_luma = unblend_roi_luma(img, region, map, 0.0, 0.0, 1.0, noise_floor);
    let base_residual =
        directional_gradient_alignment(&base_after_luma, region.width, region.height, map, 0.0, 0.0);

    // Fast path: if exact (0, 0, 1.0) already cancels the sparkle boundary cleanly (typical for lossless PNG),
    // avoid introducing any bilinear resampling blur.
    if base_residual.abs() < 0.035 {
        return RefinedParams {
            offset_x: 0.0,
            offset_y: 0.0,
            alpha_gain: 1.0,
            residual_alignment: base_residual,
            refinement_applied: false,
        };
    }

    // Stage 1: Integer offset search in [-2, +2] maximizing observed gradient alignment.
    let mut best_ox = 0.0f32;
    let mut best_oy = 0.0f32;
    let mut best_before = base_before_align;

    for oy in -2..=2 {
        for ox in -2..=2 {
            if ox == 0 && oy == 0 {
                continue;
            }
            let score = directional_gradient_alignment(
                &luma_before,
                region.width,
                region.height,
                map,
                ox as f32,
                oy as f32,
            );
            // Require a meaningful improvement margin (+0.03) over exact (0, 0) to prevent overfitting noise.
            if score > best_before + 0.03 {
                best_before = score;
                best_ox = ox as f32;
                best_oy = oy as f32;
            }
        }
    }

    // Stage 2: Subpixel search (+/- 0.5px at 0.25px step) around the best integer offset.
    let base_sub_x = best_ox;
    let base_sub_y = best_oy;
    for sy in [-0.5f32, -0.25, 0.0, 0.25, 0.5] {
        for sx in [-0.5f32, -0.25, 0.0, 0.25, 0.5] {
            if sx == 0.0 && sy == 0.0 {
                continue;
            }
            let cand_x = base_sub_x + sx;
            let cand_y = base_sub_y + sy;
            let score = directional_gradient_alignment(
                &luma_before,
                region.width,
                region.height,
                map,
                cand_x,
                cand_y,
            );
            if score > best_before + 0.02 {
                best_before = score;
                best_ox = cand_x;
                best_oy = cand_y;
            }
        }
    }

    // Stage 3: Monotonic 1D bisection on alpha gain g in [0.85, 1.15] to drive residual sparkle edge -> 0.
    let eval_residual = |g: f32| -> f32 {
        let luma = unblend_roi_luma(img, region, map, best_ox, best_oy, g, noise_floor);
        directional_gradient_alignment(&luma, region.width, region.height, map, best_ox, best_oy)
    };

    let mut lo = 0.85f32;
    let mut hi = 1.15f32;
    let r_lo = eval_residual(lo);
    let r_hi = eval_residual(hi);

    let mut best_gain = 1.0f32;
    let mut best_res = eval_residual(1.0);

    if r_lo * r_hi <= 0.0 {
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            let r_mid = eval_residual(mid);
            if r_mid.abs() < best_res.abs() {
                best_res = r_mid;
                best_gain = mid;
            }
            if r_mid > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    } else {
        // Endpoint clamp if true gain lies slightly outside [0.85, 1.15].
        if r_lo.abs() < best_res.abs() {
            best_res = r_lo;
            best_gain = lo;
        }
        if r_hi.abs() < best_res.abs() {
            best_res = r_hi;
            best_gain = hi;
        }
    }

    // Keep exact baseline unless adaptive refinement genuinely lowers residual edge energy.
    if best_res.abs() + 0.01 < base_residual.abs() {
        RefinedParams {
            offset_x: best_ox,
            offset_y: best_oy,
            alpha_gain: best_gain,
            residual_alignment: best_res,
            refinement_applied: true,
        }
    } else {
        RefinedParams {
            offset_x: 0.0,
            offset_y: 0.0,
            alpha_gain: 1.0,
            residual_alignment: base_residual,
            refinement_applied: false,
        }
    }
}

/// Builds an amplified visual difference map between `before` and `after` so users
/// can inspect exactly which pixels were restored (zero difference = black).
pub fn build_diff_heatmap(before: &RgbaImage, after: &RgbaImage, amplification: f32) -> RgbaImage {
    let (w, h) = before.dimensions();
    let mut out: RgbaImage = ImageBuffer::new(w, h);
    if after.dimensions() != (w, h) {
        return out;
    }

    for (x, y, p_out) in out.enumerate_pixels_mut() {
        let a = before.get_pixel(x, y);
        let b = after.get_pixel(x, y);
        let dr = (a[0] as i32 - b[0] as i32).abs() as f32;
        let dg = (a[1] as i32 - b[1] as i32).abs() as f32;
        let db = (a[2] as i32 - b[2] as i32).abs() as f32;
        let mag = ((dr + dg + db) / 3.0) * amplification;

        if mag < 0.5 {
            *p_out = Rgba([10, 12, 18, 255]);
        } else {
            // Cyan -> Amber -> Bright Magenta intensity ramp
            let t = (mag / 255.0).clamp(0.0, 1.0);
            let r = (t * 255.0).round() as u8;
            let g = ((1.0 - (t - 0.5).abs() * 2.0).max(0.15) * 230.0).round() as u8;
            let bl = ((1.0 - t) * 240.0 + 30.0).clamp(0.0, 255.0).round() as u8;
            *p_out = Rgba([r, g, bl, 255]);
        }
    }

    out
}
