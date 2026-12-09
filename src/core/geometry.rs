use serde::{Deserialize, Serialize};

/// Resolution threshold above which Gemini / Nano Banana switches from 48px to 96px.
pub const LARGE_IMAGE_THRESHOLD: u32 = 1024;

/// Standard watermark layout preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WatermarkSize {
    Small48,
    Large96,
    Custom(u32, u32),
}

impl WatermarkSize {
    pub fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Small48 => (48, 48),
            Self::Large96 => (96, 96),
            Self::Custom(w, h) => (w, h),
        }
    }

    pub fn default_margins(self) -> (u32, u32) {
        match self {
            Self::Small48 => (32, 32),
            Self::Large96 => (64, 64),
            Self::Custom(w, h) => {
                if w >= 80 && h >= 80 {
                    (64, 64)
                } else {
                    (32, 32)
                }
            }
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Small48 => "48x48".to_string(),
            Self::Large96 => "96x96".to_string(),
            Self::Custom(w, h) => format!("{w}x{h}"),
        }
    }
}

/// Pixel bounding box of the watermark inside the full target image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatermarkRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub size_kind: WatermarkSize,
}

/// Resolves the standard Gemini / Nano Banana watermark region for the given image dimensions.
///
/// Images strictly larger than 1024px on both axes receive the 96x96 logo with a 64px margin;
/// all other sizes receive the 48x48 logo with a 32px margin.
pub fn resolve_default_region(img_w: u32, img_h: u32) -> Option<WatermarkRegion> {
    let size = if img_w > LARGE_IMAGE_THRESHOLD && img_h > LARGE_IMAGE_THRESHOLD {
        WatermarkSize::Large96
    } else {
        WatermarkSize::Small48
    };
    resolve_region(img_w, img_h, Some(size), None, None)
}

/// Resolves a watermark region with optional explicit size and margin overrides.
pub fn resolve_region(
    img_w: u32,
    img_h: u32,
    size_override: Option<WatermarkSize>,
    margin_x_override: Option<u32>,
    margin_y_override: Option<u32>,
) -> Option<WatermarkRegion> {
    let default_kind = if img_w > LARGE_IMAGE_THRESHOLD && img_h > LARGE_IMAGE_THRESHOLD {
        WatermarkSize::Large96
    } else {
        WatermarkSize::Small48
    };
    let size_kind = size_override.unwrap_or(default_kind);

    let (w, h) = size_kind.dimensions();
    let (def_mx, def_my) = size_kind.default_margins();
    let mx = margin_x_override.unwrap_or(def_mx);
    let my = margin_y_override.unwrap_or(def_my);

    let req_w = w.checked_add(mx)?;
    let req_h = h.checked_add(my)?;
    if img_w < req_w || img_h < req_h {
        return None;
    }

    Some(WatermarkRegion {
        x: img_w - req_w,
        y: img_h - req_h,
        width: w,
        height: h,
        size_kind,
    })
}

/// Returns the alternate standard preset (48 <-> 96) if it fits inside the image.
/// Used as a secondary check for cropped or resized inputs.
pub fn alternate_region(img_w: u32, img_h: u32, primary: WatermarkRegion) -> Option<WatermarkRegion> {
    let alt = match primary.size_kind {
        WatermarkSize::Small48 => WatermarkSize::Large96,
        WatermarkSize::Large96 => WatermarkSize::Small48,
        WatermarkSize::Custom(_, _) => return None,
    };
    resolve_region(img_w, img_h, Some(alt), None, None)
}
