//! Mac-parity meeting capsule controls (`CapsuleStartButton` / `CapsuleStopButton` /
//! `RecordLight`) and floating `MeetingPopup` card layout, state, and hit-testing.

#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::lx::meeting_detect::MeetingCandidate;

pub const SURFACE_RGBA: [f64; 4] = [
    0x0d as f64 / 255.0,
    0x09 as f64 / 255.0,
    0x07 as f64 / 255.0,
    0.95,
];
pub const BORDER_RGBA: [f64; 4] = [
    0x3b as f64 / 255.0,
    0x25 as f64 / 255.0,
    0x16 as f64 / 255.0,
    1.0,
];
pub const GHOST_RGBA: [f64; 4] = [1.0, 1.0, 1.0, 0.08];
pub const GHOST_HOVER_RGBA: [f64; 4] = [1.0, 1.0, 1.0, 0.14];
pub const GHOST_TEXT_RGBA: [f64; 4] = [
    0xcf as f64 / 255.0,
    0xc3 as f64 / 255.0,
    0xb6 as f64 / 255.0,
    1.0,
];
pub const RECORD_RGBA: [f64; 4] = [
    0xc8 as f64 / 255.0,
    0x32 as f64 / 255.0,
    0x1f as f64 / 255.0,
    1.0,
];
pub const RECORD_HOVER_RGBA: [f64; 4] = [
    0xdc as f64 / 255.0,
    0x3f as f64 / 255.0,
    0x2c as f64 / 255.0,
    1.0,
];
pub const SAVED_BORDER_RGBA: [f64; 4] = [
    0x2c as f64 / 255.0,
    0x3b as f64 / 255.0,
    0x2f as f64 / 255.0,
    1.0,
];
pub const SAVED_TEXT_RGBA: [f64; 4] = [
    0xbf as f64 / 255.0,
    0xe8 as f64 / 255.0,
    0xcb as f64 / 255.0,
    1.0,
];
pub const RECORD_LIGHT_RGBA: [f64; 4] = [1.0, 0x3b as f64 / 255.0, 0x2f as f64 / 255.0, 1.0];
pub const START_FILL_RGBA: [f64; 4] = [
    0x1a as f64 / 255.0,
    0x12 as f64 / 255.0,
    0x0d as f64 / 255.0,
    0.94,
];

pub const QUESTION_TTL: Duration = Duration::from_secs(16);
pub const UNDO_TTL: Duration = Duration::from_secs(6);
pub const SAVED_TTL: Duration = Duration::from_millis(1600);

/// Pulsing `#ff3b2f` recording light (`1.2 s` ease-in-out between `1.0` and `0.25`).
pub fn record_light_opacity(secs: f64) -> f64 {
    let period = 1.2;
    let phase = (secs % period) / period;
    let leg = if phase < 0.5 {
        phase * 2.0
    } else {
        (1.0 - phase) * 2.0
    };
    let eased = (1.0 - (std::f64::consts::PI * leg).cos()) * 0.5;
    1.0 - 0.75 * eased
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeetingPopupKind {
    Hidden,
    AskOnce { candidate: MeetingCandidate },
    AskRule { candidate: MeetingCandidate },
    Undo { text: String, rule_key: String },
    Saved,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeetingUiAction {
    StartManual,
    StopManual,
    AskOnceRecord(MeetingCandidate),
    AskOnceNotNow(MeetingCandidate),
    AskRuleAlways(MeetingCandidate),
    AskRuleOnce(MeetingCandidate),
    AskRuleNotNow(MeetingCandidate),
    AskRuleNever(MeetingCandidate),
    UndoRule(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PopupButtonKind {
    PrimaryRecord,
    Ghost,
}

#[derive(Clone, Debug)]
pub struct PopupButtonSpec {
    pub id: u8,
    pub label: String,
    pub kind: PopupButtonKind,
    /// Logical rectangle inside the card surface `(x, y, w, h)`.
    pub rect: [f64; 4],
}

#[derive(Clone, Debug)]
pub struct PopupCardLayout {
    pub width: f64,
    pub height: f64,
    pub corner_radius: f64,
    pub title: String,
    pub subtitle: Option<String>,
    pub saved_toast: bool,
    pub buttons: Vec<PopupButtonSpec>,
}

const BTN_H: f64 = 28.0;
const BTN_GAP: f64 = 8.0;
const CARD_PAD_X: f64 = 14.0;
const CARD_PAD_Y: f64 = 12.0;

fn approx_btn_width(label: &str) -> f64 {
    (label.chars().count() as f64 * 7.2 + 24.0).max(66.0)
}

pub fn card_layout(kind: &MeetingPopupKind) -> Option<PopupCardLayout> {
    match kind {
        MeetingPopupKind::Hidden => None,
        MeetingPopupKind::Saved => Some(PopupCardLayout {
            width: 156.0,
            height: 36.0,
            corner_radius: 18.0,
            title: "Saved to Notes".into(),
            subtitle: None,
            saved_toast: true,
            buttons: Vec::new(),
        }),
        MeetingPopupKind::AskOnce { candidate } => {
            let w = 304.0;
            let labels = [
                ("Not now", PopupButtonKind::Ghost, 0u8),
                ("Record", PopupButtonKind::PrimaryRecord, 1u8),
            ];
            let widths: Vec<f64> = labels.iter().map(|(l, _, _)| approx_btn_width(l)).collect();
            let total_w: f64 = widths.iter().sum::<f64>() + BTN_GAP;
            let mut x = w - CARD_PAD_X - total_w;
            let y = 52.0;
            let mut buttons = Vec::new();
            for ((label, bk, id), bw) in labels.iter().zip(widths.iter()) {
                buttons.push(PopupButtonSpec {
                    id: *id,
                    label: (*label).into(),
                    kind: *bk,
                    rect: [x, y, *bw, BTN_H],
                });
                x += *bw + BTN_GAP;
            }
            Some(PopupCardLayout {
                width: w,
                height: 92.0,
                corner_radius: 14.0,
                title: format!("{} call detected", candidate.meeting),
                subtitle: Some("Record transcript & notes locally?".into()),
                saved_toast: false,
                buttons,
            })
        }
        MeetingPopupKind::AskRule { candidate } => {
            let labels = [
                ("Never", PopupButtonKind::Ghost, 3u8),
                ("Not now", PopupButtonKind::Ghost, 2u8),
                ("Just once", PopupButtonKind::Ghost, 1u8),
                ("Always", PopupButtonKind::PrimaryRecord, 0u8),
            ];
            let title = format!(
                "Record this and future {} calls automatically?",
                candidate.meeting
            );
            let title_need_w = title.chars().count() as f64 * 7.4 + CARD_PAD_X * 2.0 + 16.0;
            let widths: Vec<f64> = labels.iter().map(|(l, _, _)| approx_btn_width(l)).collect();
            let total_w: f64 = widths.iter().sum::<f64>() + BTN_GAP * (widths.len() as f64 - 1.0);
            let w = (total_w + CARD_PAD_X * 2.0)
                .max(title_need_w)
                .clamp(380.0, 480.0);
            let mut x = w - CARD_PAD_X - total_w;
            let y = 44.0;
            let mut buttons = Vec::new();
            for ((label, bk, id), bw) in labels.iter().zip(widths.iter()) {
                buttons.push(PopupButtonSpec {
                    id: *id,
                    label: (*label).into(),
                    kind: *bk,
                    rect: [x, y, *bw, BTN_H],
                });
                x += *bw + BTN_GAP;
            }
            Some(PopupCardLayout {
                width: w,
                height: 84.0,
                corner_radius: 14.0,
                title,
                subtitle: None,
                saved_toast: false,
                buttons,
            })
        }
        MeetingPopupKind::Undo { text, .. } => {
            let bw = approx_btn_width("Undo");
            let w = (text.chars().count() as f64 * 7.2 + bw + CARD_PAD_X * 2.0 + 18.0)
                .clamp(240.0, 440.0);
            let h = 48.0;
            let bx = w - CARD_PAD_X - bw;
            let by = (h - BTN_H) * 0.5;
            Some(PopupCardLayout {
                width: w,
                height: h,
                corner_radius: 13.0,
                title: text.clone(),
                subtitle: None,
                saved_toast: false,
                buttons: vec![PopupButtonSpec {
                    id: 0,
                    label: "Undo".into(),
                    kind: PopupButtonKind::Ghost,
                    rect: [bx, by, bw, BTN_H],
                }],
            })
        }
    }
}

pub fn hit_test_button(layout: &PopupCardLayout, lx: f64, ly: f64) -> Option<u8> {
    for btn in &layout.buttons {
        let [x, y, w, h] = btn.rect;
        if lx >= x && lx <= x + w && ly >= y && ly <= y + h {
            return Some(btn.id);
        }
    }
    None
}

pub fn action_for_hit(kind: &MeetingPopupKind, btn_id: u8) -> Option<MeetingUiAction> {
    match (kind, btn_id) {
        (MeetingPopupKind::AskOnce { candidate }, 0) => {
            Some(MeetingUiAction::AskOnceNotNow(candidate.clone()))
        }
        (MeetingPopupKind::AskOnce { candidate }, 1) => {
            Some(MeetingUiAction::AskOnceRecord(candidate.clone()))
        }
        (MeetingPopupKind::AskRule { candidate }, 0) => {
            Some(MeetingUiAction::AskRuleAlways(candidate.clone()))
        }
        (MeetingPopupKind::AskRule { candidate }, 1) => {
            Some(MeetingUiAction::AskRuleOnce(candidate.clone()))
        }
        (MeetingPopupKind::AskRule { candidate }, 2) => {
            Some(MeetingUiAction::AskRuleNotNow(candidate.clone()))
        }
        (MeetingPopupKind::AskRule { candidate }, 3) => {
            Some(MeetingUiAction::AskRuleNever(candidate.clone()))
        }
        (MeetingPopupKind::Undo { rule_key, .. }, 0) => {
            Some(MeetingUiAction::UndoRule(rule_key.clone()))
        }
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct MeetingOverlayState {
    pub recording: bool,
    pub popup: MeetingPopupKind,
    pub popup_expires_at: Option<Instant>,
}

impl Default for MeetingOverlayState {
    fn default() -> Self {
        Self {
            recording: false,
            popup: MeetingPopupKind::Hidden,
            popup_expires_at: None,
        }
    }
}

fn state_lock() -> &'static Mutex<MeetingOverlayState> {
    static STATE: OnceLock<Mutex<MeetingOverlayState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(MeetingOverlayState::default()))
}

type WakerFn = Box<dyn Fn() + Send + Sync>;

fn actions_lock() -> &'static Mutex<VecDeque<MeetingUiAction>> {
    static ACTIONS: OnceLock<Mutex<VecDeque<MeetingUiAction>>> = OnceLock::new();
    ACTIONS.get_or_init(|| Mutex::new(VecDeque::new()))
}

fn waker_lock() -> &'static Mutex<Option<WakerFn>> {
    static WAKER: OnceLock<Mutex<Option<WakerFn>>> = OnceLock::new();
    WAKER.get_or_init(|| Mutex::new(None))
}

pub fn set_action_waker<F: Fn() + Send + Sync + 'static>(cb: F) {
    if let Ok(mut guard) = waker_lock().lock() {
        *guard = Some(Box::new(cb));
    }
}

pub fn set_recording(recording: bool) {
    if let Ok(mut guard) = state_lock().lock() {
        guard.recording = recording;
    }
}

pub fn show_popup(popup: MeetingPopupKind, ttl: Duration) {
    if let Ok(mut guard) = state_lock().lock() {
        guard.popup = popup;
        guard.popup_expires_at = Some(Instant::now() + ttl);
    }
}

pub fn hide_popup() {
    if let Ok(mut guard) = state_lock().lock() {
        guard.popup = MeetingPopupKind::Hidden;
        guard.popup_expires_at = None;
    }
}

pub fn snapshot_state() -> MeetingOverlayState {
    if let Ok(mut guard) = state_lock().lock() {
        if let Some(exp) = guard.popup_expires_at {
            if Instant::now() >= exp {
                guard.popup = MeetingPopupKind::Hidden;
                guard.popup_expires_at = None;
            }
        }
        return guard.clone();
    }
    MeetingOverlayState::default()
}

pub fn push_action(action: MeetingUiAction) {
    if let Ok(mut q) = actions_lock().lock() {
        q.push_back(action);
    }
    if let Ok(guard) = waker_lock().lock() {
        if let Some(cb) = guard.as_ref() {
            cb();
        }
    }
}

pub fn drain_actions() -> Vec<MeetingUiAction> {
    let mut out = Vec::new();
    if let Ok(mut q) = actions_lock().lock() {
        while let Some(act) = q.pop_front() {
            out.push(act);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_candidate() -> MeetingCandidate {
        MeetingCandidate {
            meeting: "Google Meet".into(),
            rule_key: "meet.google.com".into(),
            app_id: "chrome".into(),
            note_title: "Google Meet".into(),
        }
    }

    #[test]
    fn ask_rule_hit_testing_maps_all_four_buttons() {
        let cand = sample_candidate();
        let kind = MeetingPopupKind::AskRule {
            candidate: cand.clone(),
        };
        let layout = card_layout(&kind).unwrap();
        assert_eq!(layout.buttons.len(), 4);

        for btn in &layout.buttons {
            let [x, y, w, h] = btn.rect;
            let hit = hit_test_button(&layout, x + w * 0.5, y + h * 0.5);
            assert_eq!(hit, Some(btn.id));
            assert!(action_for_hit(&kind, btn.id).is_some());
        }
        assert_eq!(hit_test_button(&layout, 2.0, 2.0), None);
    }

    #[test]
    fn record_light_pulses_within_mac_bounds() {
        assert!((record_light_opacity(0.0) - 1.0).abs() < 1e-6);
        assert!((record_light_opacity(0.6) - 0.25).abs() < 1e-6);
        assert!((record_light_opacity(1.2) - 1.0).abs() < 1e-6);
    }
}
