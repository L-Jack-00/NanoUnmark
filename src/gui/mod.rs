pub mod preview;
pub mod state;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;

use eframe::egui::{self, Color32, RichText, Stroke, Vec2};

use crate::core::alpha_map::{AlphaMap, DEFAULT_ALPHA_NOISE_FLOOR, DEFAULT_LOGO_RGB};
use crate::core::blender::build_diff_heatmap;
use crate::core::geometry::WatermarkSize;
use crate::core::{RemovalConfig, RemovalMode, RemovalStatus, WatermarkEngine};
use crate::gui::preview::{render_preview_canvas, PreviewTextures};
use crate::gui::state::{
    PreviewBundle, PreviewViewMode, SidebarTab, UiActivity, WorkerMessage, ZoomTarget,
};
use crate::io::{
    collect_image_files, load_image, process_batch_parallel, resolve_output_path,
    save_image_atomic, AppPreferences, BatchOptions, BatchSummary, OutputFormat,
};

const APP_ICON_PNG: &[u8] = include_bytes!("../../assets/app_icon.png");

/// Starts the native desktop interface.
pub fn launch_gui(initial_file: Option<PathBuf>) -> eframe::Result<()> {
    let icon = load_window_icon();
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Nano-Unmark — 나노바나나 워터마크 역산 복원기")
        .with_inner_size([1180.0, 760.0])
        .with_min_inner_size([860.0, 560.0])
        .with_drag_and_drop(true);

    if let Some(icon_data) = icon {
        viewport = viewport.with_icon(Arc::new(icon_data));
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "Nano-Unmark",
        options,
        Box::new(move |cc| {
            configure_fonts(&cc.egui_ctx);
            configure_theme(&cc.egui_ctx);
            let mut app = NanoUnmarkApp::new(cc.egui_ctx.clone());
            if let Some(path) = initial_file {
                app.start_preview_job(path);
            }
            Ok(Box::new(app))
        }),
    )
}

fn load_window_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?;
    let small = img.resize_exact(128, 128, image::imageops::FilterType::Lanczos3);
    let rgba = small.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some(egui::IconData {
        rgba: rgba.into_raw(),
        width,
        height,
    })
}

fn configure_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let candidates: &[&str] = &[
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\gulim.ttc",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ];

    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "system_korean".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "system_korean".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("system_korean".to_owned());
            break;
        }
    }

    ctx.set_fonts(fonts);
}

fn configure_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(17, 21, 30);
    visuals.window_fill = Color32::from_rgb(20, 24, 34);
    visuals.extreme_bg_color = Color32::from_rgb(12, 15, 22);
    visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(24, 29, 42);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(42, 50, 68));
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(30, 37, 52);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(40, 50, 72);
    visuals.widgets.active.bg_fill = Color32::from_rgb(52, 68, 96);
    visuals.selection.bg_fill = Color32::from_rgb(45, 118, 128);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(72, 230, 198));
    ctx.set_visuals(visuals);
}

struct NanoUnmarkApp {
    ctx: egui::Context,
    engine: WatermarkEngine,
    prefs: AppPreferences,
    active_tab: SidebarTab,
    activity: UiActivity,

    // Preview state
    current_file: Option<PathBuf>,
    preview: Option<PreviewBundle>,
    textures: Option<PreviewTextures>,
    view_mode: PreviewViewMode,
    zoom_target: ZoomTarget,
    split_ratio: f32,

    // Batch state
    batch_inputs: Vec<PathBuf>,
    batch_out_dir: Option<PathBuf>,
    batch_recursive: bool,
    batch_in_place: bool,
    batch_log: Vec<String>,
    batch_summary: Option<BatchSummary>,

    // Calibration state
    custom_map_label: Option<String>,
    calibrate_size: Option<WatermarkSize>,

    // Status message & worker coordination
    status_banner: Option<(String, bool)>,
    tx: Sender<WorkerMessage>,
    rx: Receiver<WorkerMessage>,
    cancel_flag: Arc<AtomicBool>,
}

impl NanoUnmarkApp {
    fn new(ctx: egui::Context) -> Self {
        let engine = WatermarkEngine::with_embedded_maps()
            .expect("embedded calibration maps must be valid");
        let prefs = AppPreferences::load();
        let zoom_target = if prefs.zoom_corner_default {
            ZoomTarget::WatermarkCorner
        } else {
            ZoomTarget::FullImage
        };
        let (tx, rx) = mpsc::channel();

        Self {
            ctx,
            engine,
            prefs,
            active_tab: SidebarTab::Single,
            activity: UiActivity::Idle,
            current_file: None,
            preview: None,
            textures: None,
            view_mode: PreviewViewMode::SplitCompare,
            zoom_target,
            split_ratio: 0.5,
            batch_inputs: Vec::new(),
            batch_out_dir: None,
            batch_recursive: true,
            batch_in_place: false,
            batch_log: Vec::new(),
            batch_summary: None,
            custom_map_label: None,
            calibrate_size: None,
            status_banner: None,
            tx,
            rx,
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    fn current_removal_config(&self) -> RemovalConfig {
        RemovalConfig {
            mode: self.prefs.mode,
            detection_threshold: self.prefs.detection_threshold,
            force: self.prefs.force,
            try_alternate_size: true,
            size_override: None,
            margin_x_override: None,
            margin_y_override: None,
            alpha_noise_floor: DEFAULT_ALPHA_NOISE_FLOOR,
        }
    }

    fn start_preview_job(&mut self, path: PathBuf) {
        if !matches!(self.activity, UiActivity::Idle) {
            return;
        }
        self.current_file = Some(path.clone());
        self.activity = UiActivity::ProcessingPreview;
        self.status_banner = Some(("이미지를 분석하고 픽셀을 역산하는 중...".to_string(), false));

        let engine = self.engine.clone();
        let cfg = self.current_removal_config();
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            let res = (|| -> Result<PreviewBundle, String> {
                let loaded = load_image(&path).map_err(|e| e.to_string())?;
                let before = loaded.to_rgba8();
                let processed = engine
                    .process_image(&before, &cfg)
                    .map_err(|e| e.to_string())?;
                let diff_heatmap = build_diff_heatmap(&before, &processed.image, 6.0);
                let highlight_region = processed.detection.as_ref().map(|d| d.region);
                Ok(PreviewBundle {
                    source_path: path,
                    before,
                    after: processed.image,
                    diff_heatmap,
                    status: processed.status,
                    detection: processed.detection,
                    params: processed.params,
                    highlight_region,
                })
            })();

            match res {
                Ok(bundle) => {
                    let _ = tx.send(WorkerMessage::PreviewReady(Box::new(bundle)));
                }
                Err(msg) => {
                    let _ = tx.send(WorkerMessage::PreviewError(msg));
                }
            }
            ctx.request_repaint();
        });
    }

    fn start_batch_job(&mut self) {
        if !matches!(self.activity, UiActivity::Idle) {
            return;
        }
        let files = collect_image_files(&self.batch_inputs, self.batch_recursive);
        if files.is_empty() {
            self.status_banner = Some(("처리할 이미지 파일이 없습니다.".to_string(), true));
            return;
        }

        let total = files.len();
        self.activity = UiActivity::BatchRunning { done: 0, total };
        self.batch_log.clear();
        self.batch_summary = None;
        self.cancel_flag.store(false, Ordering::SeqCst);
        self.status_banner = Some((format!("일괄 복원 진행 중 (0 / {total})"), false));

        let engine = self.engine.clone();
        let cfg = self.current_removal_config();
        let base_dir = if self.batch_inputs.len() == 1 && self.batch_inputs[0].is_dir() {
            Some(self.batch_inputs[0].clone())
        } else {
            None
        };
        let opts = BatchOptions {
            output_file: None,
            output_dir: self.batch_out_dir.clone(),
            suffix: "_clean".to_string(),
            in_place: self.batch_in_place,
            format: self.prefs.output_format,
            recursive: self.batch_recursive,
        };
        let cancel = Arc::clone(&self.cancel_flag);
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            let counter = std::sync::atomic::AtomicUsize::new(0);
            let summary = process_batch_parallel(
                &engine,
                &files,
                base_dir.as_deref(),
                &cfg,
                &opts,
                &cancel,
                |item| {
                    let done = counter.fetch_add(1, Ordering::Relaxed) + 1;
                    let _ = tx.send(WorkerMessage::BatchProgress {
                        done,
                        total,
                        item: item.clone(),
                    });
                    ctx.request_repaint();
                },
            );
            let _ = tx.send(WorkerMessage::BatchFinished(summary));
            ctx.request_repaint();
        });
    }

    fn start_calibration_job(&mut self, sample_path: PathBuf, save_path: Option<PathBuf>) {
        if !matches!(self.activity, UiActivity::Idle) {
            return;
        }
        self.activity = UiActivity::ProcessingPreview;
        self.status_banner = Some(("검은 배경 샘플에서 알파 맵을 추출하는 중...".to_string(), false));

        let size_override = self.calibrate_size;
        let tx = self.tx.clone();
        let ctx = self.ctx.clone();

        thread::spawn(move || {
            let res = (|| -> Result<(AlphaMap, crate::core::geometry::WatermarkRegion, Option<PathBuf>), String> {
                let img = load_image(&sample_path).map_err(|e| e.to_string())?;
                let (map, region) =
                    AlphaMap::calibrate_from_black_sample(&img, size_override, None)
                        .map_err(|e| e.to_string())?;
                if let Some(ref dest) = save_path {
                    map.to_background_image()
                        .save(dest)
                        .map_err(|e| e.to_string())?;
                }
                Ok((map, region, save_path))
            })();

            match res {
                Ok((map, region, saved_path)) => {
                    let _ = tx.send(WorkerMessage::CalibrationReady {
                        map,
                        region,
                        saved_path,
                    });
                }
                Err(msg) => {
                    let _ = tx.send(WorkerMessage::CalibrationError(msg));
                }
            }
            ctx.request_repaint();
        });
    }

    fn poll_worker_messages(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                WorkerMessage::PreviewReady(bundle) => {
                    let tex = PreviewTextures::from_bundle(&self.ctx, &bundle);
                    let status_text = match bundle.status {
                        RemovalStatus::Removed => {
                            if bundle.params.refinement_applied {
                                format!(
                                    "복원 완료 — 미세 보정 적용 (dx={:+.2}, dy={:+.2}, gain={:.3})",
                                    bundle.params.offset_x,
                                    bundle.params.offset_y,
                                    bundle.params.alpha_gain
                                )
                            } else {
                                "복원 완료 — 원본 픽셀 정확 역산".to_string()
                            }
                        }
                        RemovalStatus::ForcedRemoved => {
                            "강제 복원 완료 — 감지 임계값 미만이지만 사용자 요청으로 역산 적용".to_string()
                        }
                        RemovalStatus::SkippedNoWatermark => {
                            "워터마크가 감지되지 않아 원본 픽셀을 그대로 유지했습니다.".to_string()
                        }
                        RemovalStatus::SkippedTooSmall => {
                            "해상도가 워터마크 규격보다 작아 건너뛰었습니다.".to_string()
                        }
                    };
                    self.textures = Some(tex);
                    self.preview = Some(*bundle);
                    self.activity = UiActivity::Idle;
                    self.status_banner = Some((status_text, false));
                }
                WorkerMessage::PreviewError(err) => {
                    self.activity = UiActivity::Idle;
                    self.status_banner = Some((format!("이미지 처리 오류: {err}"), true));
                }
                WorkerMessage::BatchProgress { done, total, item } => {
                    self.activity = UiActivity::BatchRunning { done, total };
                    self.status_banner = Some((format!("일괄 복원 진행 중 ({done} / {total})"), false));
                    let name = item
                        .input
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("파일");
                    let entry = if let Some(ref err) = item.error {
                        format!("[오류] {name}: {err}")
                    } else {
                        match item.status {
                            Some(RemovalStatus::Removed) => format!("[복원] {name}"),
                            Some(RemovalStatus::ForcedRemoved) => format!("[강제 복원] {name}"),
                            Some(RemovalStatus::SkippedNoWatermark) => format!("[건너뜀] {name} (미감지)"),
                            Some(RemovalStatus::SkippedTooSmall) => format!("[건너뜀] {name} (해상도 작음)"),
                            None => format!("[중단] {name}"),
                        }
                    };
                    self.batch_log.push(entry);
                }
                WorkerMessage::BatchFinished(summary) => {
                    self.activity = UiActivity::Idle;
                    let msg = if summary.cancelled {
                        format!(
                            "사용자 요청으로 중단됨 (복원 {}, 건너뜀 {}, 오류 {})",
                            summary.removed + summary.forced,
                            summary.skipped,
                            summary.errors
                        )
                    } else {
                        format!(
                            "일괄 완료 — 전체 {}장 중 복원 {}, 건너뜀 {}, 오류 {}",
                            summary.total,
                            summary.removed + summary.forced,
                            summary.skipped,
                            summary.errors
                        )
                    };
                    let has_err = summary.errors > 0;
                    self.batch_summary = Some(summary);
                    self.status_banner = Some((msg, has_err));
                }
                WorkerMessage::CalibrationReady {
                    map,
                    region,
                    saved_path,
                } => {
                    self.activity = UiActivity::Idle;
                    let label = format!(
                        "커스텀 {}x{} (최대 알파 {:.2})",
                        region.width, region.height, map.max_alpha
                    );
                    self.engine.set_custom_map(Some(map));
                    self.custom_map_label = Some(label);
                    let saved_note = saved_path
                        .map(|p| format!(" -> {}", p.display()))
                        .unwrap_or_default();
                    self.status_banner = Some((
                        format!("커스텀 알파 맵 추출 및 즉시 적용 완료{saved_note}"),
                        false,
                    ));
                    if let Some(file) = self.current_file.clone() {
                        self.start_preview_job(file);
                    }
                }
                WorkerMessage::CalibrationError(err) => {
                    self.activity = UiActivity::Idle;
                    self.status_banner = Some((format!("캘리브레이션 오류: {err}"), true));
                }
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }

        if dropped.len() == 1 && dropped[0].is_file() && self.active_tab != SidebarTab::Batch {
            self.active_tab = SidebarTab::Single;
            self.start_preview_job(dropped[0].clone());
        } else {
            self.active_tab = SidebarTab::Batch;
            for p in dropped {
                if !self.batch_inputs.contains(&p) {
                    self.batch_inputs.push(p);
                }
            }
            self.status_banner = Some((
                format!("일괄 처리 목록에 항목 추가 완료 (총 {}개 대상)", self.batch_inputs.len()),
                false,
            ));
        }
    }

    fn save_current_preview(&mut self) {
        let Some(ref bundle) = self.preview else {
            return;
        };

        let default_out = resolve_output_path(
            &bundle.source_path,
            None,
            &BatchOptions {
                format: self.prefs.output_format,
                ..Default::default()
            },
            false,
        );
        let default_name = default_out
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("restored.png");

        let mut dialog = rfd::FileDialog::new().set_file_name(default_name);
        if let Some(parent) = default_out.parent() {
            dialog = dialog.set_directory(parent);
        }
        dialog = dialog.add_filter("이미지 파일", &["png", "jpg", "jpeg", "webp", "bmp"]);

        if let Some(dest) = dialog.save_file() {
            match save_image_atomic(&bundle.after, &dest, self.prefs.output_format) {
                Ok(()) => {
                    self.status_banner = Some((format!("저장 완료: {}", dest.display()), false));
                }
                Err(e) => {
                    self.status_banner = Some((format!("저장 실패: {e}"), true));
                }
            }
        }
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.heading(RichText::new("Nano-Unmark").strong().color(Color32::from_rgb(235, 242, 255)));
            ui.label(RichText::new("v1.0.0").small().color(Color32::from_rgb(130, 145, 172)));
        });
        ui.label(
            RichText::new("역알파 블렌딩 무손실 픽셀 복원")
                .small()
                .color(Color32::from_rgb(122, 208, 192)),
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.active_tab, SidebarTab::Single, "단일 복원");
            ui.selectable_value(&mut self.active_tab, SidebarTab::Batch, "일괄 처리");
            ui.selectable_value(&mut self.active_tab, SidebarTab::Calibrate, "캘리브레이션");
        });
        ui.separator();

        let busy = !matches!(self.activity, UiActivity::Idle);

        match self.active_tab {
            SidebarTab::Single => self.render_single_tab(ui, busy),
            SidebarTab::Batch => self.render_batch_tab(ui, busy),
            SidebarTab::Calibrate => self.render_calibrate_tab(ui, busy),
        }
    }

    fn render_single_tab(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.add_space(4.0);
        if ui
            .add_enabled(!busy, egui::Button::new("이미지 열기...").min_size(Vec2::new(ui.available_width(), 32.0)))
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("이미지", &["png", "jpg", "jpeg", "webp", "bmp"])
                .pick_file()
            {
                self.start_preview_job(path);
            }
        }
        ui.label(
            RichText::new("또는 창에 이미지를 드래그&드롭하세요.")
                .small()
                .color(Color32::from_rgb(145, 158, 180)),
        );

        ui.add_space(10.0);
        ui.label(RichText::new("복원 옵션").strong());
        ui.add_space(4.0);

        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui
                .radio_value(&mut self.prefs.mode, RemovalMode::Adaptive, "적응형 보정")
                .on_hover_text("무손실 PNG는 정확 역산하고, JPEG 압축·미세 오프셋만 자동 보정합니다.")
                .changed();
            changed |= ui
                .radio_value(&mut self.prefs.mode, RemovalMode::Exact, "정확 역산")
                .on_hover_text("표준 고정 좌표와 1.0 게인으로 순수 수식만 적용합니다.")
                .changed();
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("감지 민감도");
            changed |= ui
                .add(egui::Slider::new(&mut self.prefs.detection_threshold, 0.05..=0.70).fixed_decimals(2))
                .changed();
        });

        changed |= ui
            .checkbox(&mut self.prefs.force, "미감지 시에도 강제 복원")
            .on_hover_text("자동 감지가 임계값 미만이어도 표준 위치에 역산을 적용합니다.")
            .changed();

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label("저장 형식:");
            ui.radio_value(&mut self.prefs.output_format, OutputFormat::Png, "무손실 PNG");
            ui.radio_value(&mut self.prefs.output_format, OutputFormat::Preserve, "원본 유지");
        });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!busy && self.current_file.is_some(), egui::Button::new("다시 계산"))
                .clicked()
                || (changed && !busy && self.current_file.is_some())
            {
                if let Some(path) = self.current_file.clone() {
                    self.start_preview_job(path);
                }
            }

            let can_save = !busy && self.preview.is_some();
            if ui
                .add_enabled(
                    can_save,
                    egui::Button::new(RichText::new("복원 이미지 저장...").strong())
                        .fill(Color32::from_rgb(36, 108, 118)),
                )
                .clicked()
            {
                self.save_current_preview();
            }
        });

        if let Some(ref map_lbl) = self.custom_map_label {
            ui.add_space(6.0);
            ui.label(RichText::new(format!("활성 맵: {map_lbl}")).small().color(Color32::from_rgb(122, 208, 192)));
        }

        // Detection & restoration metrics panel
        if let Some(ref bundle) = self.preview {
            ui.add_space(12.0);
            ui.separator();
            ui.label(RichText::new("분석 결과").strong());
            ui.add_space(4.0);

            let (w, h) = bundle.before.dimensions();
            egui::Grid::new("metrics_grid")
                .num_columns(2)
                .spacing([12.0, 4.0])
                .show(ui, |ui| {
                    ui.label("해상도:");
                    ui.label(format!("{w} × {h} px"));
                    ui.end_row();

                    if let Some(ref det) = bundle.detection {
                        ui.label("워터마크 규격:");
                        ui.label(format!(
                            "{} @ ({}, {})",
                            det.region.size_kind.label(),
                            det.region.x,
                            det.region.y
                        ));
                        ui.end_row();

                        ui.label("감지 신뢰도:");
                        let color = if det.detected {
                            Color32::from_rgb(95, 224, 168)
                        } else {
                            Color32::from_rgb(230, 178, 92)
                        };
                        ui.label(RichText::new(format!("{:.1}%", det.confidence * 100.0)).color(color));
                        ui.end_row();

                        ui.label("윤곽 정렬 변화:");
                        ui.label(format!(
                            "{:+.3} → {:+.3}",
                            det.directional_align_before, det.directional_align_after
                        ));
                        ui.end_row();
                    }

                    ui.label("적용 보정:");
                    if bundle.params.refinement_applied {
                        ui.label(format!(
                            "dx={:+.2}, dy={:+.2}, gain={:.3}",
                            bundle.params.offset_x, bundle.params.offset_y, bundle.params.alpha_gain
                        ));
                    } else {
                        ui.label("정확 역산 (0, 0, 1.000)");
                    }
                    ui.end_row();
                });
        }
    }

    fn render_batch_tab(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(!busy, egui::Button::new("파일 추가...")).clicked() {
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter("이미지", &["png", "jpg", "jpeg", "webp", "bmp"])
                    .pick_files()
                {
                    for f in files {
                        if !self.batch_inputs.contains(&f) {
                            self.batch_inputs.push(f);
                        }
                    }
                }
            }
            if ui.add_enabled(!busy, egui::Button::new("폴더 추가...")).clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    if !self.batch_inputs.contains(&dir) {
                        self.batch_inputs.push(dir);
                    }
                }
            }
            if ui.add_enabled(!busy && !self.batch_inputs.is_empty(), egui::Button::new("비우기")).clicked() {
                self.batch_inputs.clear();
                self.batch_log.clear();
                self.batch_summary = None;
            }
        });

        ui.add_space(6.0);
        ui.checkbox(&mut self.batch_recursive, "하위 폴더 포함");
        ui.checkbox(&mut self.batch_in_place, "원본 파일 안전 덮어쓰기");

        if !self.batch_in_place {
            ui.horizontal(|ui| {
                if ui.add_enabled(!busy, egui::Button::new("출력 폴더 지정...")).clicked() {
                    self.batch_out_dir = rfd::FileDialog::new().pick_folder();
                }
                if self.batch_out_dir.is_some() && ui.small_button("해제").clicked() {
                    self.batch_out_dir = None;
                }
            });
            let out_desc = self
                .batch_out_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "원본과 같은 폴더 (*_clean.png)".to_string());
            ui.label(RichText::new(out_desc).small().color(Color32::from_rgb(150, 165, 190)));
        }

        ui.add_space(6.0);
        ui.label(RichText::new(format!("대기 목록 ({}개 대상)", self.batch_inputs.len())).strong());
        egui::ScrollArea::vertical()
            .id_salt("batch_inputs_scroll")
            .max_height(110.0)
            .show(ui, |ui| {
                for p in &self.batch_inputs {
                    ui.label(RichText::new(p.display().to_string()).small());
                }
            });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    !busy && !self.batch_inputs.is_empty(),
                    egui::Button::new(RichText::new("일괄 복원 시작").strong())
                        .fill(Color32::from_rgb(36, 108, 118)),
                )
                .clicked()
            {
                self.start_batch_job();
            }

            if let UiActivity::BatchRunning { done, total } = self.activity {
                if ui
                    .add(egui::Button::new("즉시 중단").fill(Color32::from_rgb(142, 46, 52)))
                    .clicked()
                {
                    self.cancel_flag.store(true, Ordering::SeqCst);
                }
                let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                ui.add(egui::ProgressBar::new(frac).text(format!("{done}/{total}")));
            }
        });

        if !self.batch_log.is_empty() {
            ui.add_space(8.0);
            ui.separator();
            ui.label(RichText::new("처리 기록").strong());
            egui::ScrollArea::vertical()
                .id_salt("batch_log_scroll")
                .max_height(220.0)
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for line in &self.batch_log {
                        ui.label(RichText::new(line).small());
                    }
                });
        }
    }

    fn render_calibrate_tab(&mut self, ui: &mut egui::Ui, busy: bool) {
        ui.add_space(4.0);
        ui.label(
            RichText::new(
                "워터마크 디자인이 변경되었을 때 순수 검은 배경(#000000) 샘플 이미지에서 \
                 새 알파 맵을 추출하거나 기존 PNG 맵을 직접 불러올 수 있습니다.",
            )
            .small()
            .color(Color32::from_rgb(168, 180, 202)),
        );

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label("추출 크기:");
            ui.radio_value(&mut self.calibrate_size, None, "자동");
            ui.radio_value(&mut self.calibrate_size, Some(WatermarkSize::Small48), "48px");
            ui.radio_value(&mut self.calibrate_size, Some(WatermarkSize::Large96), "96px");
        });

        ui.add_space(6.0);
        if ui
            .add_enabled(
                !busy,
                egui::Button::new("검은 배경 샘플에서 추출...").min_size(Vec2::new(ui.available_width(), 30.0)),
            )
            .clicked()
        {
            if let Some(sample) = rfd::FileDialog::new()
                .add_filter("이미지", &["png", "jpg", "jpeg", "webp"])
                .pick_file()
            {
                let save_dest = rfd::FileDialog::new()
                    .set_file_name("custom_alpha_map.png")
                    .add_filter("PNG", &["png"])
                    .save_file();
                self.start_calibration_job(sample, save_dest);
            }
        }

        ui.add_space(6.0);
        if ui
            .add_enabled(
                !busy,
                egui::Button::new("기존 알파 맵 PNG 불러오기...").min_size(Vec2::new(ui.available_width(), 30.0)),
            )
            .clicked()
        {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("PNG", &["png"])
                .pick_file()
            {
                match load_image(&path).and_then(|img| {
                    AlphaMap::from_background_image(&img, DEFAULT_ALPHA_NOISE_FLOOR, DEFAULT_LOGO_RGB)
                        .map_err(Into::into)
                }) {
                    Ok(map) => {
                        self.custom_map_label = Some(format!(
                            "{} ({}x{})",
                            path.file_name().and_then(|s| s.to_str()).unwrap_or("custom"),
                            map.width,
                            map.height
                        ));
                        self.engine.set_custom_map(Some(map));
                        self.status_banner = Some(("커스텀 알파 맵을 적용했습니다.".to_string(), false));
                        if let Some(file) = self.current_file.clone() {
                            self.start_preview_job(file);
                        }
                    }
                    Err(e) => {
                        self.status_banner = Some((format!("알파 맵 로드 실패: {e}"), true));
                    }
                }
            }
        }

        ui.add_space(6.0);
        if ui
            .add_enabled(
                !busy && self.engine.has_custom_map(),
                egui::Button::new("기본 내장 맵(48/96)으로 되돌리기").min_size(Vec2::new(ui.available_width(), 28.0)),
            )
            .clicked()
        {
            self.engine.set_custom_map(None);
            self.custom_map_label = None;
            self.status_banner = Some(("기본 내장 알파 맵(48px / 96px)으로 복귀했습니다.".to_string(), false));
            if let Some(file) = self.current_file.clone() {
                self.start_preview_job(file);
            }
        }
    }
}

impl eframe::App for NanoUnmarkApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_worker_messages();
        self.handle_dropped_files(ctx);

        // Top toolbar for preview mode & zoom toggle
        egui::TopBottomPanel::top("top_toolbar")
            .exact_height(40.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("보기:").color(Color32::from_rgb(155, 168, 192)));
                    ui.selectable_value(&mut self.view_mode, PreviewViewMode::SplitCompare, "분할 비교");
                    ui.selectable_value(&mut self.view_mode, PreviewViewMode::AfterOnly, "복원 후");
                    ui.selectable_value(&mut self.view_mode, PreviewViewMode::BeforeOnly, "원본");
                    ui.selectable_value(&mut self.view_mode, PreviewViewMode::DiffHeatmap, "복원 차이(Diff)");

                    ui.separator();
                    ui.label(RichText::new("영역:").color(Color32::from_rgb(155, 168, 192)));
                    if ui
                        .selectable_value(&mut self.zoom_target, ZoomTarget::WatermarkCorner, "워터마크 확대")
                        .clicked()
                    {
                        self.prefs.zoom_corner_default = true;
                    }
                    if ui
                        .selectable_value(&mut self.zoom_target, ZoomTarget::FullImage, "전체 이미지")
                        .clicked()
                    {
                        self.prefs.zoom_corner_default = false;
                    }

                    if let Some(ref bundle) = self.preview {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let fname = bundle
                                .source_path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("");
                            ui.label(RichText::new(fname).small().color(Color32::from_rgb(160, 175, 200)));
                        });
                    }
                });
            });

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar")
            .exact_height(28.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if let Some((ref text, is_err)) = self.status_banner {
                        let color = if is_err {
                            Color32::from_rgb(245, 120, 120)
                        } else {
                            Color32::from_rgb(138, 218, 200)
                        };
                        ui.label(RichText::new(text).small().color(color));
                    } else {
                        ui.label(
                            RichText::new("준비됨 — 이미지를 열어 역알파 블렌딩 복원을 확인하세요.")
                                .small()
                                .color(Color32::from_rgb(130, 145, 170)),
                        );
                    }
                });
            });

        // Left sidebar
        egui::SidePanel::left("control_sidebar")
            .resizable(false)
            .exact_width(310.0)
            .show(ctx, |ui| {
                self.render_sidebar(ui);
            });

        // Main preview viewport
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(ref textures) = self.textures {
                render_preview_canvas(
                    ui,
                    textures,
                    self.view_mode,
                    self.zoom_target,
                    &mut self.split_ratio,
                );
            } else {
                ui.centered_and_justified(|ui| {
                    ui.vertical_centered(|ui| {
                        ui.add_space(ui.available_height() * 0.36);
                        ui.label(
                            RichText::new("여기에 나노바나나 이미지를 드래그&드롭하세요")
                                .size(20.0)
                                .color(Color32::from_rgb(205, 215, 235)),
                        );
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new("덧칠 없이 우측 하단 스파클 워터마크의 색값을 수학적으로 역산 복원합니다.")
                                .color(Color32::from_rgb(132, 148, 174)),
                        );
                    });
                });
            }
        });

        // Drag-and-drop hover overlay
        let hovering_files = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovering_files {
            let screen = ctx.screen_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::new("drop_overlay"),
            ));
            painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(12, 18, 28, 200));
            painter.rect_stroke(
                screen.shrink(16.0),
                12.0,
                Stroke::new(2.5_f32, Color32::from_rgb(72, 230, 198)),
                egui::StrokeKind::Inside,
            );
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "이미지 또는 폴더를 놓아 복원 시작",
                egui::FontId::proportional(24.0),
                Color32::from_rgb(225, 248, 242),
            );
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.cancel_flag.store(true, Ordering::SeqCst);
        self.prefs.save_sync();
    }
}
