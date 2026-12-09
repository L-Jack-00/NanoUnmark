use image::{DynamicImage, ImageBuffer, Rgb, RgbImage};

use crate::core::geometry::{resolve_region, WatermarkRegion, WatermarkSize};
use crate::core::CoreError;

/// Reference 48x48 sparkle watermark map captured on a black background (MIT License).
pub const EMBEDDED_BG_48: &[u8] = include_bytes!("../../assets/bg_48.png");
/// Reference 96x96 sparkle watermark map captured on a black background (MIT License).
pub const EMBEDDED_BG_96: &[u8] = include_bytes!("../../assets/bg_96.png");

/// Default threshold that cleanly removes JPEG capture quantization noise (0..6)
/// present outside the sparkle silhouette while preserving all anti-aliased logo edges (>= 8).
pub const DEFAULT_ALPHA_NOISE_FLOOR: f32 = 7.0 / 255.0;

/// Strict minimum alpha threshold for synthetically noiseless calibration maps.
pub const STRICT_ALPHA_NOISE_FLOOR: f32 = 0.002;

/// Upper bound on alpha to prevent division-by-zero blowup as (1 - alpha) -> 0.
pub const MAX_ALPHA: f32 = 0.99;

/// Pure white RGB intensity of the standard Gemini / Nano Banana sparkle overlay.
pub const DEFAULT_LOGO_RGB: [f32; 3] = [255.0, 255.0, 255.0];

/// Normalized transparency map of a watermark along with precomputed Sobel gradients
/// for fast correlation-based detection and subpixel alignment.
#[derive(Debug, Clone)]
pub struct AlphaMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
    pub grad_x: Vec<f32>,
    pub grad_y: Vec<f32>,
    pub grad_mag: Vec<f32>,
    pub logo_rgb: [f32; 3],
    pub active_pixels: usize,
    pub max_alpha: f32,
}

impl AlphaMap {
    /// Loads the embedded 48x48 calibration map.
    pub fn embedded_48() -> Result<Self, CoreError> {
        let img = image::load_from_memory(EMBEDDED_BG_48)
            .map_err(|e| CoreError::AssetDecode(format!("embedded bg_48.png: {e}")))?;
        Self::from_background_image(&img, DEFAULT_ALPHA_NOISE_FLOOR, DEFAULT_LOGO_RGB)
    }

    /// Loads the embedded 96x96 calibration map.
    pub fn embedded_96() -> Result<Self, CoreError> {
        let img = image::load_from_memory(EMBEDDED_BG_96)
            .map_err(|e| CoreError::AssetDecode(format!("embedded bg_96.png: {e}")))?;
        Self::from_background_image(&img, DEFAULT_ALPHA_NOISE_FLOOR, DEFAULT_LOGO_RGB)
    }

    /// Extracts an `AlphaMap` from a watermark image captured against a pure black (`#000000`) background.
    ///
    /// On a black background, forward compositing yields `C_marked = alpha * 255`,
    /// so `alpha = max(R, G, B) / 255.0`. Values below `noise_floor` are zeroed so
    /// surrounding image pixels stay bit-exact.
    pub fn from_background_image(
        img: &DynamicImage,
        noise_floor: f32,
        logo_rgb: [f32; 3],
    ) -> Result<Self, CoreError> {
        let rgb = img.to_rgb8();
        let (width, height) = rgb.dimensions();
        if width < 8 || height < 8 {
            return Err(CoreError::InvalidAlphaMap(format!(
                "alpha map dimensions {width}x{height} are too small (minimum 8x8)"
            )));
        }

        let len = (width as usize) * (height as usize);
        let mut values = Vec::with_capacity(len);
        let mut active_pixels = 0usize;
        let mut max_alpha = 0.0f32;

        for pixel in rgb.pixels() {
            let peak = pixel[0].max(pixel[1]).max(pixel[2]) as f32 / 255.0;
            let cleaned = if peak < noise_floor {
                0.0
            } else {
                peak.min(MAX_ALPHA)
            };
            if cleaned > 0.0 {
                active_pixels += 1;
                if cleaned > max_alpha {
                    max_alpha = cleaned;
                }
            }
            values.push(cleaned);
        }

        if active_pixels == 0 || max_alpha < 0.05 {
            return Err(CoreError::InvalidAlphaMap(
                "alpha map contains no visible watermark signal".to_string(),
            ));
        }

        let (grad_x, grad_y, grad_mag) = compute_sobel(&values, width, height);

        Ok(Self {
            width,
            height,
            values,
            grad_x,
            grad_y,
            grad_mag,
            logo_rgb,
            active_pixels,
            max_alpha,
        })
    }

    /// Extracts a reusable calibration alpha map from a full-size image generated on a pure black background.
    pub fn calibrate_from_black_sample(
        sample: &DynamicImage,
        size_override: Option<WatermarkSize>,
        margin_override: Option<(u32, u32)>,
    ) -> Result<(Self, WatermarkRegion), CoreError> {
        let rgb = sample.to_rgb8();
        let (img_w, img_h) = rgb.dimensions();

        let region = resolve_region(
            img_w,
            img_h,
            size_override,
            margin_override.map(|m| m.0),
            margin_override.map(|m| m.1),
        )
        .ok_or(CoreError::ImageTooSmall {
            width: img_w,
            height: img_h,
        })?;

        let crop = image::imageops::crop_imm(
            &rgb,
            region.x,
            region.y,
            region.width,
            region.height,
        )
        .to_image();

        // Estimate background quantization noise from the four 3x3 corner patches of the cropped ROI.
        let mut corner_max = 0u8;
        let patch = 3.min(region.width / 4).min(region.height / 4).max(1);
        for &(cx, cy) in &[
            (0, 0),
            (region.width - patch, 0),
            (0, region.height - patch),
            (region.width - patch, region.height - patch),
        ] {
            for dy in 0..patch {
                for dx in 0..patch {
                    let p = crop.get_pixel(cx + dx, cy + dy);
                    corner_max = corner_max.max(p[0].max(p[1]).max(p[2]));
                }
            }
        }
        // Keep corner noise guard bounded so a non-black border does not wipe the entire logo.
        let adaptive_floor = if corner_max <= 10 {
            ((corner_max as f32) + 1.5) / 255.0
        } else {
            DEFAULT_ALPHA_NOISE_FLOOR
        };

        let map = Self::from_background_image(
            &DynamicImage::ImageRgb8(crop),
            adaptive_floor.max(STRICT_ALPHA_NOISE_FLOOR),
            DEFAULT_LOGO_RGB,
        )?;

        Ok((map, region))
    }

    /// Exports this alpha map as a grayscale RGB image on a black background, compatible with `from_background_image`.
    pub fn to_background_image(&self) -> RgbImage {
        let mut out: RgbImage = ImageBuffer::new(self.width, self.height);
        for (i, &alpha) in self.values.iter().enumerate() {
            let x = (i as u32) % self.width;
            let y = (i as u32) / self.width;
            let v = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x, y, Rgb([v, v, v]));
        }
        out
    }

    /// Reads an exact integer pixel value (0.0 if out of bounds).
    #[inline]
    pub fn get(&self, x: i32, y: i32) -> f32 {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return 0.0;
        }
        self.values[(y as usize) * (self.width as usize) + (x as usize)]
    }

    /// Bilinearly samples the alpha map at fractional coordinates `(x, y)`.
    /// Coordinates outside `[0, width - 1] x [0, height - 1]` fade cleanly to `0.0`.
    #[inline]
    pub fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        if x < -1.0 || y < -1.0 || x > self.width as f32 || y > self.height as f32 {
            return 0.0;
        }
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - (x0 as f32);
        let fy = y - (y0 as f32);

        let v00 = self.get(x0, y0);
        let v10 = self.get(x0 + 1, y0);
        let v01 = self.get(x0, y0 + 1);
        let v11 = self.get(x0 + 1, y0 + 1);

        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        top + (bot - top) * fy
    }

    /// Bilinearly samples the precomputed gradient `(gx, gy)` at fractional coordinates.
    #[inline]
    pub fn sample_grad_bilinear(&self, x: f32, y: f32) -> (f32, f32) {
        if x < -1.0 || y < -1.0 || x > self.width as f32 || y > self.height as f32 {
            return (0.0, 0.0);
        }
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - (x0 as f32);
        let fy = y - (y0 as f32);

        let get_g = |arr: &[f32], ix: i32, iy: i32| -> f32 {
            if ix < 0 || iy < 0 || ix >= self.width as i32 || iy >= self.height as i32 {
                0.0
            } else {
                arr[(iy as usize) * (self.width as usize) + (ix as usize)]
            }
        };

        let gx00 = get_g(&self.grad_x, x0, y0);
        let gx10 = get_g(&self.grad_x, x0 + 1, y0);
        let gx01 = get_g(&self.grad_x, x0, y0 + 1);
        let gx11 = get_g(&self.grad_x, x0 + 1, y0 + 1);
        let gx = (gx00 + (gx10 - gx00) * fx) * (1.0 - fy) + (gx01 + (gx11 - gx01) * fx) * fy;

        let gy00 = get_g(&self.grad_y, x0, y0);
        let gy10 = get_g(&self.grad_y, x0 + 1, y0);
        let gy01 = get_g(&self.grad_y, x0, y0 + 1);
        let gy11 = get_g(&self.grad_y, x0 + 1, y0 + 1);
        let gy = (gy00 + (gy10 - gy00) * fx) * (1.0 - fy) + (gy01 + (gy11 - gy01) * fx) * fy;

        (gx, gy)
    }
}

/// Computes normalized 3x3 Sobel gradients `(gx, gy, mag)` on a 2D float grid.
pub(crate) fn compute_sobel(data: &[f32], width: u32, height: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = width as usize;
    let h = height as usize;
    let len = w * h;
    let mut gx = vec![0.0f32; len];
    let mut gy = vec![0.0f32; len];
    let mut mag = vec![0.0f32; len];

    if w < 3 || h < 3 {
        return (gx, gy, mag);
    }

    for y in 1..(h - 1) {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;
        for x in 1..(w - 1) {
            let tl = data[r0 + x - 1];
            let tc = data[r0 + x];
            let tr = data[r0 + x + 1];
            let ml = data[r1 + x - 1];
            let mr = data[r1 + x + 1];
            let bl = data[r2 + x - 1];
            let bc = data[r2 + x];
            let br = data[r2 + x + 1];

            let dx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let dy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let idx = r1 + x;
            gx[idx] = dx;
            gy[idx] = dy;
            mag[idx] = (dx * dx + dy * dy).sqrt();
        }
    }

    (gx, gy, mag)
}
