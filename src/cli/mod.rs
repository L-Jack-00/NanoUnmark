use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;

use crate::core::alpha_map::{AlphaMap, DEFAULT_ALPHA_NOISE_FLOOR, DEFAULT_LOGO_RGB};
use crate::core::detector::{DetectionReport, DEFAULT_DETECTION_THRESHOLD};
use crate::core::geometry::WatermarkSize;
use crate::core::{RemovalConfig, RemovalMode, RemovalStatus, WatermarkEngine};
use crate::io::{
    collect_image_files, load_image, process_batch_parallel, BatchOptions, OutputFormat,
};

#[derive(Debug, Parser)]
#[command(
    name = "nano-unmark",
    version,
    about = "나노바나나(Gemini) 워터마크 역알파 블렌딩 무손실 복원 도구"
)]
pub struct Cli {
    /// Launch the graphical interface directly (optionally opening an initial image).
    #[arg(long, value_name = "FILE")]
    pub gui: Option<Option<PathBuf>>,

    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Quick mode: pass one or more image files/folders directly (e.g. drag-and-drop onto the executable).
    #[arg(value_name = "INPUTS")]
    pub quick_inputs: Vec<PathBuf>,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Remove visible sparkle watermarks via mathematical reverse alpha blending.
    Remove(RemoveArgs),

    /// Inspect images and report watermark confidence without modifying any files.
    Detect(DetectArgs),

    /// Extract a custom alpha map PNG from a full-size black-background watermark sample.
    Calibrate(CalibrateArgs),
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ModeArg {
    Adaptive,
    Exact,
}

impl From<ModeArg> for RemovalMode {
    fn from(value: ModeArg) -> Self {
        match value {
            ModeArg::Adaptive => RemovalMode::Adaptive,
            ModeArg::Exact => RemovalMode::Exact,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum FormatArg {
    Png,
    Preserve,
}

impl From<FormatArg> for OutputFormat {
    fn from(value: FormatArg) -> Self {
        match value {
            FormatArg::Png => OutputFormat::Png,
            FormatArg::Preserve => OutputFormat::Preserve,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SizeArg {
    #[value(name = "48")]
    S48,
    #[value(name = "96")]
    S96,
}

impl From<SizeArg> for WatermarkSize {
    fn from(value: SizeArg) -> Self {
        match value {
            SizeArg::S48 => WatermarkSize::Small48,
            SizeArg::S96 => WatermarkSize::Large96,
        }
    }
}

#[derive(Debug, Args)]
pub struct RemoveArgs {
    /// Input image files or directories.
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,

    /// Explicit output file path (valid when processing a single image).
    #[arg(short, long)]
    pub output: Option<PathBuf>,

    /// Output directory for batch processing.
    #[arg(long)]
    pub out_dir: Option<PathBuf>,

    /// Filename suffix appended before the extension when saving beside the input.
    #[arg(long, default_value = "_clean")]
    pub suffix: String,

    /// Overwrite original files safely using atomic rename.
    #[arg(long)]
    pub in_place: bool,

    /// Output format: lossless png (default) or preserve source format.
    #[arg(long, value_enum, default_value_t = FormatArg::Png)]
    pub format: FormatArg,

    /// Restoration mode: adaptive (subpixel/gain correction) or exact.
    #[arg(long, value_enum, default_value_t = ModeArg::Adaptive)]
    pub mode: ModeArg,

    /// Minimum watermark detection confidence (0.0 - 1.0).
    #[arg(long, default_value_t = DEFAULT_DETECTION_THRESHOLD)]
    pub threshold: f32,

    /// Apply reverse blending even if automatic detection is below threshold.
    #[arg(short, long)]
    pub force: bool,

    /// Force a specific watermark size preset (48 or 96).
    #[arg(long, value_enum)]
    pub size: Option<SizeArg>,

    /// Override right margin in pixels.
    #[arg(long)]
    pub margin_x: Option<u32>,

    /// Override bottom margin in pixels.
    #[arg(long)]
    pub margin_y: Option<u32>,

    /// Path to a custom calibrated alpha map PNG (white sparkle on black background).
    #[arg(long)]
    pub alpha_map: Option<PathBuf>,

    /// Traverse subdirectories recursively when an input is a folder.
    #[arg(short, long)]
    pub recursive: bool,

    /// Emit machine-readable JSON summary to stdout.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct DetectArgs {
    /// Input image files or directories.
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,

    /// Minimum watermark detection confidence (0.0 - 1.0).
    #[arg(long, default_value_t = DEFAULT_DETECTION_THRESHOLD)]
    pub threshold: f32,

    /// Force a specific watermark size preset (48 or 96).
    #[arg(long, value_enum)]
    pub size: Option<SizeArg>,

    /// Path to a custom calibrated alpha map PNG.
    #[arg(long)]
    pub alpha_map: Option<PathBuf>,

    /// Traverse subdirectories recursively.
    #[arg(short, long)]
    pub recursive: bool,

    /// Emit machine-readable JSON output.
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Args)]
pub struct CalibrateArgs {
    /// Full-size sample image generated on a pure black (#000000) background.
    pub sample: PathBuf,

    /// Destination path for the extracted calibration map PNG.
    #[arg(short, long)]
    pub output: PathBuf,

    /// Force a specific watermark size preset (48 or 96).
    #[arg(long, value_enum)]
    pub size: Option<SizeArg>,

    /// Override right margin in pixels.
    #[arg(long)]
    pub margin_x: Option<u32>,

    /// Override bottom margin in pixels.
    #[arg(long)]
    pub margin_y: Option<u32>,
}

/// Dispatch result returned by `parse_action`.
pub enum CliAction {
    LaunchGui(Option<PathBuf>),
    RunCli(Cli),
}

pub fn parse_action() -> CliAction {
    let cli = Cli::parse();
    if let Some(opt_file) = cli.gui {
        return CliAction::LaunchGui(opt_file);
    }
    if cli.command.is_none() && cli.quick_inputs.is_empty() {
        return CliAction::LaunchGui(None);
    }
    CliAction::RunCli(cli)
}

/// Runs the parsed CLI command and returns a process exit code (`0` = ok, `1` = error, `2` = cancelled).
pub fn run_cli(cli: Cli) -> i32 {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_signal = Arc::clone(&cancel);
    let _ = ctrlc::set_handler(move || {
        cancel_signal.store(true, Ordering::SeqCst);
        eprintln!("\n[중단 요청] 현재 진행 중인 파일 저장을 마무리한 뒤 안전하게 종료합니다...");
    });

    match cli.command {
        Some(Commands::Remove(args)) => run_remove(args, &cancel),
        Some(Commands::Detect(args)) => run_detect(args, &cancel),
        Some(Commands::Calibrate(args)) => run_calibrate(args),
        None => {
            // Direct drag-and-drop or shorthand paths: `nano-unmark img1.png img2.png`
            let args = RemoveArgs {
                inputs: cli.quick_inputs,
                output: None,
                out_dir: None,
                suffix: "_clean".to_string(),
                in_place: false,
                format: FormatArg::Png,
                mode: ModeArg::Adaptive,
                threshold: DEFAULT_DETECTION_THRESHOLD,
                force: false,
                size: None,
                margin_x: None,
                margin_y: None,
                alpha_map: None,
                recursive: true,
                json: false,
            };
            run_remove(args, &cancel)
        }
    }
}

fn build_engine(custom_map_path: Option<&PathBuf>) -> Result<WatermarkEngine, String> {
    let mut engine = WatermarkEngine::with_embedded_maps().map_err(|e| e.to_string())?;
    if let Some(path) = custom_map_path {
        let img = load_image(path).map_err(|e| e.to_string())?;
        let map = AlphaMap::from_background_image(&img, DEFAULT_ALPHA_NOISE_FLOOR, DEFAULT_LOGO_RGB)
            .map_err(|e| e.to_string())?;
        engine.set_custom_map(Some(map));
    }
    Ok(engine)
}

fn run_remove(args: RemoveArgs, cancel: &AtomicBool) -> i32 {
    let engine = match build_engine(args.alpha_map.as_ref()) {
        Ok(e) => e,
        Err(msg) => {
            eprintln!("오류: {msg}");
            return 1;
        }
    };

    let files = collect_image_files(&args.inputs, args.recursive);
    if files.is_empty() {
        eprintln!("처리할 지원 이미지 파일(.png, .jpg, .webp, .bmp)을 찾지 못했습니다.");
        return 1;
    }

    let base_dir = if args.inputs.len() == 1 && args.inputs[0].is_dir() {
        Some(args.inputs[0].as_path())
    } else {
        None
    };

    let removal_cfg = RemovalConfig {
        mode: args.mode.into(),
        detection_threshold: args.threshold.clamp(0.0, 1.0),
        force: args.force,
        try_alternate_size: args.size.is_none(),
        size_override: args.size.map(Into::into),
        margin_x_override: args.margin_x,
        margin_y_override: args.margin_y,
        alpha_noise_floor: DEFAULT_ALPHA_NOISE_FLOOR,
    };

    let batch_opts = BatchOptions {
        output_file: args.output,
        output_dir: args.out_dir,
        suffix: args.suffix,
        in_place: args.in_place,
        format: args.format.into(),
        recursive: args.recursive,
    };

    let json_mode = args.json;
    let summary = process_batch_parallel(
        &engine,
        &files,
        base_dir,
        &removal_cfg,
        &batch_opts,
        cancel,
        |res| {
            if json_mode {
                return;
            }
            if let Some(ref err) = res.error {
                eprintln!("[실패] {} -> {err}", res.input.display());
            } else {
                match res.status {
                    Some(RemovalStatus::Removed) => {
                        let conf = res.detection.as_ref().map(|d| d.confidence).unwrap_or(0.0);
                        let p = res.params.unwrap_or_default();
                        let out_s = res
                            .output
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default();
                        if p.refinement_applied {
                            println!(
                                "[복원] {} -> {} (신뢰도 {:.2}, 보정 dx={:+.2}, dy={:+.2}, gain={:.3})",
                                res.input.display(),
                                out_s,
                                conf,
                                p.offset_x,
                                p.offset_y,
                                p.alpha_gain
                            );
                        } else {
                            println!(
                                "[복원] {} -> {} (신뢰도 {:.2}, 정확 역산)",
                                res.input.display(),
                                out_s,
                                conf
                            );
                        }
                    }
                    Some(RemovalStatus::ForcedRemoved) => {
                        let out_s = res
                            .output
                            .as_ref()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default();
                        println!("[강제 복원] {} -> {}", res.input.display(), out_s);
                    }
                    Some(RemovalStatus::SkippedNoWatermark) => {
                        let conf = res.detection.as_ref().map(|d| d.confidence).unwrap_or(0.0);
                        println!(
                            "[건너뜀] {} (워터마크 미감지, 신뢰도 {:.2})",
                            res.input.display(),
                            conf
                        );
                    }
                    Some(RemovalStatus::SkippedTooSmall) => {
                        println!("[건너뜀] {} (해상도가 너무 작음)", res.input.display());
                    }
                    None => {}
                }
            }
        },
    );

    if json_mode {
        match serde_json::to_string_pretty(&summary) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("JSON 직렬화 오류: {e}");
                return 1;
            }
        }
    } else {
        println!(
            "완료: 전체 {}장 | 복원 {} | 강제 복원 {} | 건너뜀 {} | 오류 {}",
            summary.total, summary.removed, summary.forced, summary.skipped, summary.errors
        );
    }

    if summary.cancelled {
        2
    } else if summary.errors > 0 {
        1
    } else {
        0
    }
}

#[derive(Debug, Serialize)]
struct DetectEntry {
    input: PathBuf,
    report: Option<DetectionReport>,
    error: Option<String>,
}

fn run_detect(args: DetectArgs, cancel: &AtomicBool) -> i32 {
    let engine = match build_engine(args.alpha_map.as_ref()) {
        Ok(e) => e,
        Err(msg) => {
            eprintln!("오류: {msg}");
            return 1;
        }
    };

    let files = collect_image_files(&args.inputs, args.recursive);
    if files.is_empty() {
        eprintln!("검사할 지원 이미지 파일을 찾지 못했습니다.");
        return 1;
    }

    let cfg = RemovalConfig {
        detection_threshold: args.threshold.clamp(0.0, 1.0),
        size_override: args.size.map(Into::into),
        try_alternate_size: args.size.is_none(),
        ..Default::default()
    };

    let mut entries = Vec::with_capacity(files.len());
    let mut had_error = false;

    for path in &files {
        if cancel.load(Ordering::Relaxed) {
            return 2;
        }
        match load_image(path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                match engine.detect_only(&rgba, &cfg) {
                    Ok(report) => {
                        if !args.json {
                            let mark = if report.detected { "감지됨" } else { "미감지" };
                            println!(
                                "[{mark}] {} | 규격 {} @ ({}, {}) | 신뢰도 {:.3} (방향 {:.3} -> {:.3}, 공간 {:.3})",
                                path.display(),
                                report.region.size_kind.label(),
                                report.region.x,
                                report.region.y,
                                report.confidence,
                                report.directional_align_before,
                                report.directional_align_after,
                                report.spatial_ncc
                            );
                        }
                        entries.push(DetectEntry {
                            input: path.clone(),
                            report: Some(report),
                            error: None,
                        });
                    }
                    Err(e) => {
                        had_error = true;
                        if !args.json {
                            eprintln!("[오류] {} -> {e}", path.display());
                        }
                        entries.push(DetectEntry {
                            input: path.clone(),
                            report: None,
                            error: Some(e.to_string()),
                        });
                    }
                }
            }
            Err(e) => {
                had_error = true;
                if !args.json {
                    eprintln!("[오류] {} -> {e}", path.display());
                }
                entries.push(DetectEntry {
                    input: path.clone(),
                    report: None,
                    error: Some(e.to_string()),
                });
            }
        }
    }

    if args.json {
        if let Ok(s) = serde_json::to_string_pretty(&entries) {
            println!("{s}");
        }
    }

    if had_error { 1 } else { 0 }
}

fn run_calibrate(args: CalibrateArgs) -> i32 {
    let img = match load_image(&args.sample) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("샘플 이미지 로드 실패: {e}");
            return 1;
        }
    };

    let margin_override = match (args.margin_x, args.margin_y) {
        (Some(mx), Some(my)) => Some((mx, my)),
        (Some(mx), None) => Some((mx, mx)),
        (None, Some(my)) => Some((my, my)),
        (None, None) => None,
    };

    let (map, region) = match AlphaMap::calibrate_from_black_sample(
        &img,
        args.size.map(Into::into),
        margin_override,
    ) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("캘리브레이션 실패: {e}");
            return 1;
        }
    };

    let exported = map.to_background_image();
    if let Some(parent) = args.output.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    if let Err(e) = exported.save(&args.output) {
        eprintln!("캘리브레이션 맵 저장 실패: {e}");
        return 1;
    }

    println!(
        "캘리브레이션 완료: {} (영역 {}x{} @ ({}, {}), 유효 픽셀 {}개, 최대 알파 {:.3})",
        args.output.display(),
        region.width,
        region.height,
        region.x,
        region.y,
        map.active_pixels,
        map.max_alpha
    );
    0
}
