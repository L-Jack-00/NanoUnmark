pub mod alpha_map;
pub mod blender;
pub mod detector;
pub mod geometry;

use image::{DynamicImage, RgbaImage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::core::alpha_map::{AlphaMap, DEFAULT_ALPHA_NOISE_FLOOR};
use crate::core::blender::{refine_adaptive_params, remove_watermark_in_place, RefinedParams};
use crate::core::detector::{detect_watermark, DetectionReport, DEFAULT_DETECTION_THRESHOLD};
use crate::core::geometry::{alternate_region, resolve_region, WatermarkRegion, WatermarkSize};

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("failed to decode embedded or custom alpha map: {0}")]
    AssetDecode(String),

    #[error("invalid alpha map: {0}")]
    InvalidAlphaMap(String),

    #[error("image dimensions ({width}x{height}) are too small to contain the expected watermark region")]
    ImageTooSmall { width: u32, height: u32 },
}

/// Restoration precision mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RemovalMode {
    /// Runs exact standard reverse alpha blending first and refines subpixel offset / gain
    /// only when JPEG compression or micro-shifts leave residual sparkle edges.
    #[default]
    Adaptive,
    /// Uses exact integer coordinates `(0, 0)` and `gain = 1.0` strictly without resampling.
    Exact,
}

/// Runtime options controlling detection, geometry, and inverse blending.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemovalConfig {
    pub mode: RemovalMode,
    pub detection_threshold: f32,
    pub force: bool,
    pub try_alternate_size: bool,
    pub size_override: Option<WatermarkSize>,
    pub margin_x_override: Option<u32>,
    pub margin_y_override: Option<u32>,
    pub alpha_noise_floor: f32,
}

impl Default for RemovalConfig {
    fn default() -> Self {
        Self {
            mode: RemovalMode::Adaptive,
            detection_threshold: DEFAULT_DETECTION_THRESHOLD,
            force: false,
            try_alternate_size: true,
            size_override: None,
            margin_x_override: None,
            margin_y_override: None,
            alpha_noise_floor: DEFAULT_ALPHA_NOISE_FLOOR,
        }
    }
}

/// Outcome status of processing a single image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RemovalStatus {
    Removed,
    ForcedRemoved,
    SkippedNoWatermark,
    SkippedTooSmall,
}

/// Full result returned by `WatermarkEngine::process_image`.
#[derive(Debug, Clone)]
pub struct ProcessOutput {
    pub image: RgbaImage,
    pub status: RemovalStatus,
    pub detection: Option<DetectionReport>,
    pub params: RefinedParams,
}

/// Pure computational engine holding calibrated 48x48 and 96x96 alpha maps
/// (plus an optional user-calibrated override map).
#[derive(Debug, Clone)]
pub struct WatermarkEngine {
    map_48: AlphaMap,
    map_96: AlphaMap,
    custom_map: Option<AlphaMap>,
}

impl WatermarkEngine {
    /// Constructs an engine loaded with the embedded MIT-licensed 48x48 and 96x96 maps.
    pub fn with_embedded_maps() -> Result<Self, CoreError> {
        Ok(Self {
            map_48: AlphaMap::embedded_48()?,
            map_96: AlphaMap::embedded_96()?,
            custom_map: None,
        })
    }

    /// Attaches a user-supplied custom alpha map (overrides built-in size selection).
    pub fn with_custom_map(mut self, map: AlphaMap) -> Self {
        self.custom_map = Some(map);
        self
    }

    /// Replaces or clears the active custom alpha map.
    pub fn set_custom_map(&mut self, map: Option<AlphaMap>) {
        self.custom_map = map;
    }

    pub fn has_custom_map(&self) -> bool {
        self.custom_map.is_some()
    }

    pub fn map_for_size(&self, size: WatermarkSize) -> &AlphaMap {
        if let Some(ref custom) = self.custom_map {
            return custom;
        }
        match size {
            WatermarkSize::Small48 => &self.map_48,
            WatermarkSize::Large96 => &self.map_96,
            WatermarkSize::Custom(w, h) => {
                if w >= 80 && h >= 80 {
                    &self.map_96
                } else {
                    &self.map_48
                }
            }
        }
    }

    fn resolve_candidate(&self, img_w: u32, img_h: u32, config: &RemovalConfig) -> Option<(WatermarkRegion, &AlphaMap)> {
        if let Some(ref custom) = self.custom_map {
            let size = config
                .size_override
                .unwrap_or(WatermarkSize::Custom(custom.width, custom.height));
            let region = resolve_region(
                img_w,
                img_h,
                Some(size),
                config.margin_x_override,
                config.margin_y_override,
            )?;
            return Some((region, custom));
        }

        let region = resolve_region(
            img_w,
            img_h,
            config.size_override,
            config.margin_x_override,
            config.margin_y_override,
        )?;
        let map = self.map_for_size(region.size_kind);
        Some((region, map))
    }

    /// Evaluates watermark presence without modifying the input image.
    pub fn detect_only(
        &self,
        img: &RgbaImage,
        config: &RemovalConfig,
    ) -> Result<DetectionReport, CoreError> {
        let (w, h) = img.dimensions();
        let (primary_region, primary_map) =
            self.resolve_candidate(w, h, config).ok_or(CoreError::ImageTooSmall {
                width: w,
                height: h,
            })?;

        let primary_report = detect_watermark(
            img,
            primary_region,
            primary_map,
            config.detection_threshold,
            config.alpha_noise_floor,
        );

        if primary_report.detected
            || !config.try_alternate_size
            || config.size_override.is_some()
            || self.custom_map.is_some()
        {
            return Ok(primary_report);
        }

        if let Some(alt_region) = alternate_region(w, h, primary_region) {
            let alt_map = self.map_for_size(alt_region.size_kind);
            let alt_report = detect_watermark(
                img,
                alt_region,
                alt_map,
                config.detection_threshold,
                config.alpha_noise_floor,
            );
            if alt_report.confidence > primary_report.confidence {
                return Ok(alt_report);
            }
        }

        Ok(primary_report)
    }

    /// Detects and mathematically removes the visible watermark from `img`.
    pub fn process_image(
        &self,
        img: &RgbaImage,
        config: &RemovalConfig,
    ) -> Result<ProcessOutput, CoreError> {
        let (w, h) = img.dimensions();
        let Some((primary_region, _)) = self.resolve_candidate(w, h, config) else {
            return Ok(ProcessOutput {
                image: img.clone(),
                status: RemovalStatus::SkippedTooSmall,
                detection: None,
                params: RefinedParams::default(),
            });
        };

        let report = self.detect_only(img, config)?;
        if !report.detected && !config.force {
            return Ok(ProcessOutput {
                image: img.clone(),
                status: RemovalStatus::SkippedNoWatermark,
                detection: Some(report),
                params: RefinedParams::default(),
            });
        }

        let target_region = if report.detected {
            report.region
        } else {
            primary_region
        };
        let target_map = self.map_for_size(target_region.size_kind);

        let params = match config.mode {
            RemovalMode::Exact => RefinedParams {
                offset_x: 0.0,
                offset_y: 0.0,
                alpha_gain: 1.0,
                residual_alignment: report.directional_align_after,
                refinement_applied: false,
            },
            RemovalMode::Adaptive => refine_adaptive_params(
                img,
                target_region,
                target_map,
                config.alpha_noise_floor,
            ),
        };

        let mut restored = img.clone();
        remove_watermark_in_place(
            &mut restored,
            target_region,
            target_map,
            params.offset_x,
            params.offset_y,
            params.alpha_gain,
            config.alpha_noise_floor,
        );

        let status = if report.detected {
            RemovalStatus::Removed
        } else {
            RemovalStatus::ForcedRemoved
        };

        Ok(ProcessOutput {
            image: restored,
            status,
            detection: Some(report),
            params,
        })
    }

    /// Convenience helper accepting any `DynamicImage`.
    pub fn process_dynamic(
        &self,
        img: &DynamicImage,
        config: &RemovalConfig,
    ) -> Result<ProcessOutput, CoreError> {
        let rgba = img.to_rgba8();
        self.process_image(&rgba, config)
    }
}
