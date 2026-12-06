//! Linux circling/beading highlight overlay subprocess (`phonon-win snap-ring --state-file <path>`).
//!
//! Separate process matching `window.rs` so the resident daemon never links GUI toolkits
//! on its dictation thread. Transparent, undecorated, always-on-top, click-through viewport
//! painted via `egui::Painter` using the shared clockwise perimeter math from `snap.rs`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use eframe::egui;
use serde::Deserialize;

use crate::snap::{bead_frame, RectF, ScreenRect, CORNER_RADIUS_PX, RING_OUTSET_PX};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct OverlayState {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    #[serde(default)]
    pub pulse: bool,
    #[serde(default)]
    pub close: bool,
}

impl OverlayState {
    pub fn read_from(path: &Path) -> Option<Self> {
        let raw = std::fs::read_to_string(path).ok()?;
        serde_json::from_str(&raw).ok()
    }
}

pub fn run_overlay(state_file: PathBuf) -> Result<()> {
    let initial = OverlayState::read_from(&state_file)
        .context("snap-ring: failed to read initial state file")?;
    let target = ScreenRect {
        x: initial.x,
        y: initial.y,
        width: initial.width.max(16),
        height: initial.height.max(12),
    };
    let bounds = target.overlay_bounds(None);
    let viewport = egui::ViewportBuilder::default()
        .with_title("Phonon Target Highlight")
        .with_app_id("phonon-snap-ring")
        .with_decorations(false)
        .with_transparent(true)
        .with_window_level(egui::WindowLevel::AlwaysOnTop)
        .with_mouse_passthrough(true)
        .with_taskbar(false)
        .with_position(egui::pos2(bounds.x as f32, bounds.y as f32))
        .with_inner_size(egui::vec2(bounds.width as f32, bounds.height as f32));

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "Phonon Target Highlight",
        options,
        Box::new(move |_cc| Ok(Box::new(SnapRingApp::new(state_file, initial)))),
    )
    .map_err(|e| anyhow::anyhow!("snap-ring eframe error: {e}"))
}

struct SnapRingApp {
    state_file: PathBuf,
    state: OverlayState,
    started: Instant,
    last_poll: Instant,
}

impl SnapRingApp {
    fn new(state_file: PathBuf, initial: OverlayState) -> Self {
        let now = Instant::now();
        Self {
            state_file,
            state: initial,
            started: now,
            last_poll: now,
        }
    }
}

impl eframe::App for SnapRingApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx();
        if self.last_poll.elapsed() >= Duration::from_millis(60) {
            self.last_poll = Instant::now();
            if let Some(next) = OverlayState::read_from(&self.state_file) {
                if next.close {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    return;
                }
                if next != self.state {
                    self.state = next;
                    let rect = ScreenRect {
                        x: self.state.x,
                        y: self.state.y,
                        width: self.state.width.max(16),
                        height: self.state.height.max(12),
                    };
                    let bounds = rect.overlay_bounds(None);
                    ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(egui::pos2(
                        bounds.x as f32,
                        bounds.y as f32,
                    )));
                    ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                        bounds.width as f32,
                        bounds.height as f32,
                    )));
                }
            }
        }

        let target = ScreenRect {
            x: self.state.x,
            y: self.state.y,
            width: self.state.width.max(16),
            height: self.state.height.max(12),
        };
        let bounds = target.overlay_bounds(None);
        let pad_x = (target.x - bounds.x - RING_OUTSET_PX) as f32;
        let pad_y = (target.y - bounds.y - RING_OUTSET_PX) as f32;
        let box_w = (target.width + RING_OUTSET_PX * 2) as f32;
        let box_h = (target.height + RING_OUTSET_PX * 2) as f32;
        let radius = CORNER_RADIUS_PX.min(box_w.min(box_h) / 3.0);

        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("snap_ring_painter"),
        ));
        let box_rect =
            egui::Rect::from_min_size(egui::pos2(pad_x, pad_y), egui::vec2(box_w, box_h));
        let glow_alpha = if self.state.pulse { 120 } else { 58 };
        let frame_alpha = if self.state.pulse { 242 } else { 125 };

        painter.rect_stroke(
            box_rect,
            radius,
            egui::Stroke::new(
                4.5,
                egui::Color32::from_rgba_unmultiplied(232, 105, 44, glow_alpha),
            ),
            egui::StrokeKind::Middle,
        );
        painter.rect_stroke(
            box_rect,
            radius,
            egui::Stroke::new(
                1.5,
                egui::Color32::from_rgba_unmultiplied(250, 158, 86, frame_alpha),
            ),
            egui::StrokeKind::Middle,
        );

        let phase = (self.started.elapsed().as_secs_f32() / 2.2).rem_euclid(1.0);
        let bf = bead_frame(
            RectF {
                x: pad_x,
                y: pad_y,
                width: box_w,
                height: box_h,
            },
            radius,
            phase,
            20,
            4,
        );
        let mut prev = egui::pos2(bf.head.0, bf.head.1);
        for (i, pt) in bf.trail.iter().enumerate() {
            let decay = (1.0 - i as f32 / bf.trail.len().max(1) as f32).max(0.0);
            let a = (220.0 * decay * decay).round().clamp(0.0, 255.0) as u8;
            let cur = egui::pos2(pt.0, pt.1);
            painter.line_segment(
                [prev, cur],
                egui::Stroke::new(
                    1.4 + 1.8 * decay,
                    egui::Color32::from_rgba_unmultiplied(250, 158, 86, a),
                ),
            );
            prev = cur;
        }
        for (i, bead) in bf.beads.iter().enumerate() {
            let decay = (1.0 - i as f32 * 0.22).max(0.1);
            let r = if i == 0 {
                3.2
            } else {
                (2.6 - i as f32 * 0.35).max(1.2)
            };
            let center = egui::pos2(bead.0, bead.1);
            painter.circle_filled(
                center,
                r * 2.0,
                egui::Color32::from_rgba_unmultiplied(232, 105, 44, (82.0 * decay) as u8),
            );
            let (cr, cg, cb) = if i == 0 {
                (255, 224, 184)
            } else {
                (250, 158, 86)
            };
            painter.circle_filled(
                center,
                r,
                egui::Color32::from_rgba_unmultiplied(cr, cg, cb, (255.0 * decay) as u8),
            );
        }

        ctx.request_repaint_after(Duration::from_millis(16));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_state_round_trips() {
        let p =
            std::env::temp_dir().join(format!("phonon-snap-ring-test-{}.json", std::process::id()));
        std::fs::write(
            &p,
            r#"{"x":100,"y":200,"width":450,"height":90,"pulse":true,"close":false}"#,
        )
        .unwrap();
        let parsed = OverlayState::read_from(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(parsed.x, 100);
        assert_eq!(parsed.y, 200);
        assert_eq!(parsed.width, 450);
        assert_eq!(parsed.height, 90);
        assert!(parsed.pulse);
        assert!(!parsed.close);
    }
}
