use std::path::PathBuf;

use image::RgbaImage;

use crate::core::alpha_map::AlphaMap;
use crate::core::blender::RefinedParams;
use crate::core::detector::DetectionReport;
use crate::core::geometry::WatermarkRegion;
use crate::core::RemovalStatus;
use crate::io::{BatchSummary, FileJobResult};

/// Active navigation tab in the left control panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarTab {
    Single,
    Batch,
    Calibrate,
}

/// Preview canvas comparison mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewViewMode {
    SplitCompare,
    AfterOnly,
    BeforeOnly,
    DiffHeatmap,
}

/// Preview viewport framing preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZoomTarget {
    WatermarkCorner,
    FullImage,
}

/// Explicit UI activity state preventing concurrent conflicting jobs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiActivity {
    Idle,
    ProcessingPreview,
    BatchRunning { done: usize, total: usize },
}

/// Loaded preview bundle ready to be displayed or saved.
pub struct PreviewBundle {
    pub source_path: PathBuf,
    pub before: RgbaImage,
    pub after: RgbaImage,
    pub diff_heatmap: RgbaImage,
    pub status: RemovalStatus,
    pub detection: Option<DetectionReport>,
    pub params: RefinedParams,
    pub highlight_region: Option<WatermarkRegion>,
}

/// Messages sent from background worker threads back to the UI thread.
pub enum WorkerMessage {
    PreviewReady(Box<PreviewBundle>),
    PreviewError(String),
    BatchProgress {
        done: usize,
        total: usize,
        item: FileJobResult,
    },
    BatchFinished(BatchSummary),
    CalibrationReady {
        map: AlphaMap,
        region: WatermarkRegion,
        saved_path: Option<PathBuf>,
    },
    CalibrationError(String),
}
