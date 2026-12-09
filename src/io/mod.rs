use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use directories::ProjectDirs;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageFormat, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use walkdir::WalkDir;

use crate::core::blender::RefinedParams;
use crate::core::detector::DetectionReport;
use crate::core::{CoreError, RemovalConfig, RemovalMode, RemovalStatus, WatermarkEngine};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum IoError {
    #[error("failed to read image '{path}': {source}")]
    ImageRead {
        path: PathBuf,
        source: image::ImageError,
    },

    #[error("failed to write image '{path}': {source}")]
    ImageWrite {
        path: PathBuf,
        source: image::ImageError,
    },

    #[error("filesystem error at '{path}': {source}")]
    Fs {
        path: PathBuf,
        source: std::io::Error,
    },

    #[error("core processing error: {0}")]
    Core(#[from] CoreError),
}

/// Supported output encoding strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OutputFormat {
    /// Always export as lossless PNG to preserve exact restored pixel values.
    #[default]
    Png,
    /// Preserve the source file's format (JPEG saves at quality 95; unsupported extensions fall back to PNG).
    Preserve,
}

/// File naming and batch execution options.
#[derive(Debug, Clone)]
pub struct BatchOptions {
    pub output_file: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub suffix: String,
    pub in_place: bool,
    pub format: OutputFormat,
    pub recursive: bool,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            output_file: None,
            output_dir: None,
            suffix: "_clean".to_string(),
            in_place: false,
            format: OutputFormat::Png,
            recursive: false,
        }
    }
}

/// Per-file outcome emitted during single or batch runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileJobResult {
    pub input: PathBuf,
    pub output: Option<PathBuf>,
    pub status: Option<RemovalStatus>,
    pub detection: Option<DetectionReport>,
    pub params: Option<RefinedParams>,
    pub error: Option<String>,
    pub cancelled: bool,
}

/// Aggregated counters for a batch run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchSummary {
    pub total: usize,
    pub removed: usize,
    pub forced: usize,
    pub skipped: usize,
    pub errors: usize,
    pub cancelled: bool,
    pub results: Vec<FileJobResult>,
}

/// Persisted GUI preferences flushed synchronously on exit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppPreferences {
    pub mode: RemovalMode,
    pub detection_threshold: f32,
    pub force: bool,
    pub output_format: OutputFormat,
    pub zoom_corner_default: bool,
}

impl Default for AppPreferences {
    fn default() -> Self {
        Self {
            mode: RemovalMode::Adaptive,
            detection_threshold: crate::core::detector::DEFAULT_DETECTION_THRESHOLD,
            force: false,
            output_format: OutputFormat::Png,
            zoom_corner_default: true,
        }
    }
}

impl AppPreferences {
    fn config_path() -> Option<PathBuf> {
        ProjectDirs::from("com", "nano-unmark", "nano-unmark")
            .map(|dirs| dirs.config_dir().join("preferences.json"))
    }

    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        let Ok(raw) = fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save_sync(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let tmp = path.with_extension("json.tmp");
            if fs::write(&tmp, json).is_ok() {
                let _ = replace_file_atomically(&tmp, &path);
            }
        }
    }
}

/// Returns `true` if `path` has a supported image file extension.
pub fn is_supported_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp"
    )
}

/// Collects supported image files from a mixed list of files and directories.
pub fn collect_image_files(inputs: &[PathBuf], recursive: bool) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for input in inputs {
        if input.is_file() {
            if is_supported_image(input) {
                files.push(input.clone());
            }
        } else if input.is_dir() {
            let walker = if recursive {
                WalkDir::new(input)
            } else {
                WalkDir::new(input).max_depth(1)
            };
            for entry in walker.into_iter().flatten() {
                let p = entry.path();
                if p.is_file() && is_supported_image(p) {
                    files.push(p.to_path_buf());
                }
            }
        }
    }
    files.sort();
    files.dedup();
    files
}

/// Opens an image file as `DynamicImage`.
pub fn load_image(path: &Path) -> Result<DynamicImage, IoError> {
    image::open(path).map_err(|source| IoError::ImageRead {
        path: path.to_path_buf(),
        source,
    })
}

/// Computes the target output path for an input file according to `BatchOptions`.
pub fn resolve_output_path(
    input: &Path,
    base_dir: Option<&Path>,
    opts: &BatchOptions,
    single_file_mode: bool,
) -> PathBuf {
    if single_file_mode {
        if let Some(ref explicit) = opts.output_file {
            return explicit.clone();
        }
    }

    if opts.in_place {
        return input.to_path_buf();
    }

    let ext = match opts.format {
        OutputFormat::Png => "png".to_string(),
        OutputFormat::Preserve => input
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| matches!(e.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp"))
            .unwrap_or_else(|| "png".to_string()),
    };

    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    if let Some(ref out_dir) = opts.output_dir {
        let rel_parent = base_dir
            .and_then(|base| input.strip_prefix(base).ok())
            .and_then(|rel| rel.parent());
        let target_dir = match rel_parent {
            Some(rel) if !rel.as_os_str().is_empty() => out_dir.join(rel),
            _ => out_dir.clone(),
        };
        target_dir.join(format!("{stem}.{ext}"))
    } else {
        let parent = input.parent().unwrap_or_else(|| Path::new("."));
        parent.join(format!("{stem}{}.{ext}", opts.suffix))
    }
}

/// Saves `img` atomically using a same-directory temporary file and safe rename/swap
/// so interrupted writes never corrupt an existing target file.
pub fn save_image_atomic(
    img: &RgbaImage,
    dest: &Path,
    format_pref: OutputFormat,
) -> Result<(), IoError> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| IoError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }

    let ext = dest
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_else(|| "png".to_string());

    let resolved_format = match (format_pref, ext.as_str()) {
        (OutputFormat::Png, _) => ImageFormat::Png,
        (OutputFormat::Preserve, "jpg" | "jpeg") => ImageFormat::Jpeg,
        (OutputFormat::Preserve, "webp") => ImageFormat::WebP,
        (OutputFormat::Preserve, "bmp") => ImageFormat::Bmp,
        _ => ImageFormat::Png,
    };

    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".nano_unmark_tmp_{pid}_{seq}.{ext}");
    let tmp_path = parent.join(tmp_name);

    let write_res = (|| -> Result<(), IoError> {
        let file = File::create(&tmp_path).map_err(|source| IoError::Fs {
            path: tmp_path.clone(),
            source,
        })?;
        let mut writer = BufWriter::new(file);

        match resolved_format {
            ImageFormat::Jpeg => {
                let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
                let mut enc = JpegEncoder::new_with_quality(&mut writer, 95);
                enc.encode_image(&rgb).map_err(|source| IoError::ImageWrite {
                    path: dest.to_path_buf(),
                    source,
                })?;
            }
            ImageFormat::Bmp => {
                let rgb = DynamicImage::ImageRgba8(img.clone()).to_rgb8();
                rgb.write_to(&mut writer, ImageFormat::Bmp)
                    .map_err(|source| IoError::ImageWrite {
                        path: dest.to_path_buf(),
                        source,
                    })?;
            }
            fmt => {
                img.write_to(&mut writer, fmt)
                    .map_err(|source| IoError::ImageWrite {
                        path: dest.to_path_buf(),
                        source,
                    })?;
            }
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    replace_file_atomically(&tmp_path, dest).map_err(|source| {
        let _ = fs::remove_file(&tmp_path);
        IoError::Fs {
            path: dest.to_path_buf(),
            source,
        }
    })
}

/// Replaces `dest` with `tmp_path` safely on Windows and Unix without leaving `dest` missing on failure.
fn replace_file_atomically(tmp_path: &Path, dest: &Path) -> std::io::Result<()> {
    match fs::rename(tmp_path, dest) {
        Ok(()) => Ok(()),
        Err(first_err) if dest.exists() => {
            let pid = std::process::id();
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let backup = dest.with_extension(format!("bak_{pid}_{seq}"));
            fs::rename(dest, &backup)?;
            match fs::rename(tmp_path, dest) {
                Ok(()) => {
                    let _ = fs::remove_file(&backup);
                    Ok(())
                }
                Err(rename_err) => {
                    // Roll back backup if the second rename fails.
                    let _ = fs::rename(&backup, dest);
                    let err = if rename_err.kind() == std::io::ErrorKind::Other {
                        first_err
                    } else {
                        rename_err
                    };
                    Err(err)
                }
            }
        }
        Err(err) => Err(err),
    }
}

/// Processes a single file end-to-end and writes the restored output when a watermark is removed.
pub fn process_single_file(
    engine: &WatermarkEngine,
    input: &Path,
    output: &Path,
    removal_cfg: &RemovalConfig,
    output_format: OutputFormat,
) -> FileJobResult {
    let loaded = match load_image(input) {
        Ok(img) => img.to_rgba8(),
        Err(e) => {
            return FileJobResult {
                input: input.to_path_buf(),
                output: None,
                status: None,
                detection: None,
                params: None,
                error: Some(e.to_string()),
                cancelled: false,
            };
        }
    };

    let processed = match engine.process_image(&loaded, removal_cfg) {
        Ok(out) => out,
        Err(e) => {
            return FileJobResult {
                input: input.to_path_buf(),
                output: None,
                status: None,
                detection: None,
                params: None,
                error: Some(e.to_string()),
                cancelled: false,
            };
        }
    };

    match processed.status {
        RemovalStatus::Removed | RemovalStatus::ForcedRemoved => {
            if let Err(e) = save_image_atomic(&processed.image, output, output_format) {
                return FileJobResult {
                    input: input.to_path_buf(),
                    output: None,
                    status: Some(processed.status),
                    detection: processed.detection,
                    params: Some(processed.params),
                    error: Some(e.to_string()),
                    cancelled: false,
                };
            }
            FileJobResult {
                input: input.to_path_buf(),
                output: Some(output.to_path_buf()),
                status: Some(processed.status),
                detection: processed.detection,
                params: Some(processed.params),
                error: None,
                cancelled: false,
            }
        }
        RemovalStatus::SkippedNoWatermark | RemovalStatus::SkippedTooSmall => FileJobResult {
            input: input.to_path_buf(),
            output: None,
            status: Some(processed.status),
            detection: processed.detection,
            params: Some(processed.params),
            error: None,
            cancelled: false,
        },
    }
}

/// Processes multiple files in parallel using Rayon while respecting `cancel` between files.
pub fn process_batch_parallel<F>(
    engine: &WatermarkEngine,
    files: &[PathBuf],
    base_dir: Option<&Path>,
    removal_cfg: &RemovalConfig,
    batch_opts: &BatchOptions,
    cancel: &AtomicBool,
    on_progress: F,
) -> BatchSummary
where
    F: Fn(&FileJobResult) + Sync,
{
    let single_file = files.len() == 1;
    let results: Vec<FileJobResult> = files
        .par_iter()
        .map(|input| {
            if cancel.load(Ordering::Relaxed) {
                return FileJobResult {
                    input: input.clone(),
                    output: None,
                    status: None,
                    detection: None,
                    params: None,
                    error: None,
                    cancelled: true,
                };
            }
            let out_path = resolve_output_path(input, base_dir, batch_opts, single_file);
            let res = process_single_file(engine, input, &out_path, removal_cfg, batch_opts.format);
            on_progress(&res);
            res
        })
        .collect();

    let mut summary = BatchSummary {
        total: files.len(),
        cancelled: cancel.load(Ordering::Relaxed),
        ..Default::default()
    };

    for r in &results {
        if r.cancelled {
            continue;
        }
        if r.error.is_some() {
            summary.errors += 1;
        } else {
            match r.status {
                Some(RemovalStatus::Removed) => summary.removed += 1,
                Some(RemovalStatus::ForcedRemoved) => summary.forced += 1,
                Some(RemovalStatus::SkippedNoWatermark | RemovalStatus::SkippedTooSmall) => {
                    summary.skipped += 1
                }
                None => {}
            }
        }
    }

    summary.results = results;
    summary
}
