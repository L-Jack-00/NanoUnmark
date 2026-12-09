use eframe::egui::{self, Color32, ColorImage, Pos2, Rect, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use image::RgbaImage;

use crate::core::geometry::WatermarkRegion;
use crate::gui::state::{PreviewBundle, PreviewViewMode, ZoomTarget};

/// GPU texture cache for both full-image and magnified watermark-corner views.
pub struct PreviewTextures {
    pub full_before: TextureHandle,
    pub full_after: TextureHandle,
    pub full_diff: TextureHandle,
    pub crop_before: TextureHandle,
    pub crop_after: TextureHandle,
    pub crop_diff: TextureHandle,
    pub crop_rect: (u32, u32, u32, u32),
}

impl PreviewTextures {
    pub fn from_bundle(ctx: &egui::Context, bundle: &PreviewBundle) -> Self {
        let (img_w, img_h) = bundle.before.dimensions();
        let crop_rect = compute_corner_crop(img_w, img_h, bundle.highlight_region);

        let full_before = upload_rgba(ctx, "full_before", &bundle.before, TextureOptions::LINEAR);
        let full_after = upload_rgba(ctx, "full_after", &bundle.after, TextureOptions::LINEAR);
        let full_diff = upload_rgba(ctx, "full_diff", &bundle.diff_heatmap, TextureOptions::LINEAR);

        let cb = crop_rgba(&bundle.before, crop_rect);
        let ca = crop_rgba(&bundle.after, crop_rect);
        let cd = crop_rgba(&bundle.diff_heatmap, crop_rect);

        // Use NEAREST filtering on the magnified corner crop so every restored pixel is razor sharp.
        let crop_before = upload_rgba(ctx, "crop_before", &cb, TextureOptions::NEAREST);
        let crop_after = upload_rgba(ctx, "crop_after", &ca, TextureOptions::NEAREST);
        let crop_diff = upload_rgba(ctx, "crop_diff", &cd, TextureOptions::NEAREST);

        Self {
            full_before,
            full_after,
            full_diff,
            crop_before,
            crop_after,
            crop_diff,
            crop_rect,
        }
    }
}

fn upload_rgba(
    ctx: &egui::Context,
    name: &str,
    img: &RgbaImage,
    opts: TextureOptions,
) -> TextureHandle {
    let size = [img.width() as usize, img.height() as usize];
    let color_img = ColorImage::from_rgba_unmultiplied(size, img.as_raw());
    ctx.load_texture(name, color_img, opts)
}

fn compute_corner_crop(
    img_w: u32,
    img_h: u32,
    region: Option<WatermarkRegion>,
) -> (u32, u32, u32, u32) {
    if let Some(r) = region {
        let pad_x = (r.width / 2).max(24);
        let pad_y = (r.height / 2).max(24);
        let x0 = r.x.saturating_sub(pad_x);
        let y0 = r.y.saturating_sub(pad_y);
        let x1 = (r.x + r.width + pad_x).min(img_w);
        let y1 = (r.y + r.height + pad_y).min(img_h);
        (x0, y0, (x1 - x0).max(1), (y1 - y0).max(1))
    } else {
        let cw = 180.min(img_w);
        let ch = 180.min(img_h);
        (img_w - cw, img_h - ch, cw.max(1), ch.max(1))
    }
}

fn crop_rgba(img: &RgbaImage, rect: (u32, u32, u32, u32)) -> RgbaImage {
    image::imageops::crop_imm(img, rect.0, rect.1, rect.2, rect.3).to_image()
}

/// Renders the interactive image comparison canvas with draggable split curtain.
pub fn render_preview_canvas(
    ui: &mut egui::Ui,
    textures: &PreviewTextures,
    view_mode: PreviewViewMode,
    zoom_target: ZoomTarget,
    split_ratio: &mut f32,
) {
    let (before_tex, after_tex, diff_tex) = match zoom_target {
        ZoomTarget::WatermarkCorner => (
            &textures.crop_before,
            &textures.crop_after,
            &textures.crop_diff,
        ),
        ZoomTarget::FullImage => (
            &textures.full_before,
            &textures.full_after,
            &textures.full_diff,
        ),
    };

    let avail = ui.available_size();
    let tex_size = before_tex.size_vec2();
    if tex_size.x <= 0.0 || tex_size.y <= 0.0 || avail.x <= 10.0 || avail.y <= 10.0 {
        return;
    }

    let scale = (avail.x / tex_size.x).min(avail.y / tex_size.y).max(0.05);
    let draw_size = tex_size * scale;

    let (outer_rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
    let img_rect = Rect::from_center_size(outer_rect.center(), draw_size);

    let painter = ui.painter_at(outer_rect);
    painter.rect_filled(outer_rect, 6.0, Color32::from_rgb(13, 16, 23));
    painter.rect_filled(img_rect, 2.0, Color32::from_rgb(20, 24, 34));

    let full_uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

    match view_mode {
        PreviewViewMode::BeforeOnly => {
            painter.image(before_tex.id(), img_rect, full_uv, Color32::WHITE);
            draw_corner_badge(&painter, img_rect.left_top() + Vec2::new(10.0, 10.0), "원본 (Before)");
        }
        PreviewViewMode::AfterOnly => {
            painter.image(after_tex.id(), img_rect, full_uv, Color32::WHITE);
            draw_corner_badge(&painter, img_rect.left_top() + Vec2::new(10.0, 10.0), "복원 (After)");
        }
        PreviewViewMode::DiffHeatmap => {
            painter.image(diff_tex.id(), img_rect, full_uv, Color32::WHITE);
            draw_corner_badge(
                &painter,
                img_rect.left_top() + Vec2::new(10.0, 10.0),
                "복원 픽셀 차이 (6배 증폭)",
            );
        }
        PreviewViewMode::SplitCompare => {
            if (response.dragged() || response.clicked()) && img_rect.width() > 1.0 {
                if let Some(ptr) = response.interact_pointer_pos() {
                    let rel = ((ptr.x - img_rect.left()) / img_rect.width()).clamp(0.02, 0.98);
                    *split_ratio = rel;
                }
            }

            let split_x = img_rect.left() + img_rect.width() * (*split_ratio);

            // Left slice: Before
            let left_rect = Rect::from_min_max(img_rect.min, Pos2::new(split_x, img_rect.max.y));
            let left_uv = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(*split_ratio, 1.0));
            painter.image(before_tex.id(), left_rect, left_uv, Color32::WHITE);

            // Right slice: After
            let right_rect = Rect::from_min_max(Pos2::new(split_x, img_rect.min.y), img_rect.max);
            let right_uv = Rect::from_min_max(Pos2::new(*split_ratio, 0.0), Pos2::new(1.0, 1.0));
            painter.image(after_tex.id(), right_rect, right_uv, Color32::WHITE);

            // Divider line and draggable knob
            let accent = Color32::from_rgb(72, 230, 198);
            painter.line_segment(
                [Pos2::new(split_x, img_rect.top()), Pos2::new(split_x, img_rect.bottom())],
                Stroke::new(2.0_f32, accent),
            );
            let knob_center = Pos2::new(split_x, img_rect.center().y);
            painter.circle_filled(knob_center, 11.0, Color32::from_rgb(18, 22, 32));
            painter.circle_stroke(knob_center, 11.0, Stroke::new(2.0_f32, accent));
            painter.text(
                knob_center,
                egui::Align2::CENTER_CENTER,
                "↔",
                egui::FontId::proportional(12.0),
                accent,
            );

            draw_corner_badge(&painter, img_rect.left_top() + Vec2::new(10.0, 10.0), "원본");
            let right_pos = Pos2::new((img_rect.right() - 62.0).max(split_x + 8.0), img_rect.top() + 10.0);
            if right_pos.x + 52.0 <= img_rect.right() {
                draw_corner_badge(&painter, right_pos, "복원");
            }
        }
    }

    painter.rect_stroke(
        img_rect,
        2.0,
        Stroke::new(1.0_f32, Color32::from_rgb(45, 53, 72)),
        egui::StrokeKind::Outside,
    );
}

fn draw_corner_badge(painter: &egui::Painter, pos: Pos2, label: &str) {
    let font = egui::FontId::proportional(12.0);
    let galley = painter.layout_no_wrap(label.to_string(), font, Color32::from_rgb(235, 240, 250));
    let rect = Rect::from_min_size(pos, galley.size() + Vec2::new(14.0, 6.0));
    painter.rect_filled(rect, 4.0, Color32::from_rgba_unmultiplied(15, 19, 28, 210));
    painter.rect_stroke(
        rect,
        4.0,
        Stroke::new(1.0_f32, Color32::from_rgb(62, 74, 98)),
        egui::StrokeKind::Inside,
    );
    painter.galley(pos + Vec2::new(7.0, 3.0), galley, Color32::WHITE);
}
