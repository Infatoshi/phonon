//! Cross-platform sticky textbox target snap & circling/beading perimeter math.
//!
//! When a user focuses an editable text control (or terminal/code editor) and then clicks
//! onto a non-editable browser view (reading docs, scrolling, switching windows), Phonon
//! snaps the destination back to the remembered text box and renders a subtle orbiting
//! ember highlight around it so it is obvious where dictation will land.

use std::f32::consts::PI;

pub const MAX_TARGET_AGE_MS: u64 = 300_000;
pub const RING_OUTSET_PX: i32 = 4;
pub const GLOW_PADDING_PX: i32 = 14;
pub const CORNER_RADIUS_PX: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlKind {
    TextInput,
    TerminalOrEditor,
    NonEditableBrowser,
    OtherNonEditable,
    Secure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl ScreenRect {
    pub fn is_valid(&self) -> bool {
        self.width >= 16 && self.height >= 12
    }

    pub fn overlay_bounds(&self, monitor: Option<ScreenRect>) -> ScreenRect {
        let pad = RING_OUTSET_PX + GLOW_PADDING_PX;
        let x = self.x - pad;
        let y = self.y - pad;
        let width = self.width + pad * 2;
        let height = self.height + pad * 2;
        let Some(m) = monitor else {
            return ScreenRect {
                x,
                y,
                width,
                height,
            };
        };
        if m.width <= 0 || m.height <= 0 {
            return ScreenRect {
                x,
                y,
                width,
                height,
            };
        }
        let w = width.min(m.width);
        let h = height.min(m.height);
        let clamped_x = x.clamp(m.x, m.x + m.width - w);
        let clamped_y = y.clamp(m.y, m.y + m.height - h);
        ScreenRect {
            x: clamped_x,
            y: clamped_y,
            width: w,
            height: h,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RememberedTarget {
    pub pid: u32,
    pub app: String,
    pub window_id: isize,
    pub focus_id: isize,
    pub window_title: String,
    pub kind: ControlKind,
    pub rect: ScreenRect,
    pub captured_at_ms: u64,
    pub token: Option<String>,
}

impl RememberedTarget {
    pub fn is_usable_snap_source(&self) -> bool {
        matches!(
            self.kind,
            ControlKind::TextInput | ControlKind::TerminalOrEditor
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FocusObservation {
    pub pid: u32,
    pub app: String,
    pub window_id: isize,
    pub focus_id: isize,
    pub window_title: String,
    pub is_browser: bool,
    pub is_own_process: bool,
    pub kind: ControlKind,
    pub rect: Option<ScreenRect>,
    pub observed_at_ms: u64,
    pub token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapDecision {
    RememberCurrent(RememberedTarget),
    SnapTo(RememberedTarget),
    KeepArmed,
    Clear,
}

#[derive(Debug, Clone, Default)]
pub struct TargetSnapTracker {
    remembered: Option<RememberedTarget>,
}

impl TargetSnapTracker {
    pub fn new() -> Self {
        Self { remembered: None }
    }

    pub fn remembered(&self) -> Option<&RememberedTarget> {
        self.remembered.as_ref()
    }

    pub fn evaluate(
        &mut self,
        obs: FocusObservation,
        remembered_still_alive: bool,
    ) -> SnapDecision {
        if obs.is_own_process {
            return SnapDecision::KeepArmed;
        }
        if obs.kind == ControlKind::Secure {
            self.remembered = None;
            return SnapDecision::Clear;
        }
        if matches!(
            obs.kind,
            ControlKind::TextInput | ControlKind::TerminalOrEditor
        ) {
            if let Some(rect) = obs.rect.filter(ScreenRect::is_valid) {
                let target = RememberedTarget {
                    pid: obs.pid,
                    app: obs.app,
                    window_id: obs.window_id,
                    focus_id: obs.focus_id,
                    window_title: obs.window_title,
                    kind: obs.kind,
                    rect,
                    captured_at_ms: obs.observed_at_ms,
                    token: obs.token,
                };
                self.remembered = Some(target.clone());
                return SnapDecision::RememberCurrent(target);
            }
        }

        let Some(prev) = self.remembered.as_ref() else {
            return SnapDecision::KeepArmed;
        };
        if !obs.is_browser
            || obs.kind != ControlKind::NonEditableBrowser
            || !prev.is_usable_snap_source()
            || !remembered_still_alive
            || obs.observed_at_ms.saturating_sub(prev.captured_at_ms) > MAX_TARGET_AGE_MS
        {
            return SnapDecision::KeepArmed;
        }

        // Same browser window: only snap back if the tab title did not switch to a different page.
        if prev.window_id != 0
            && prev.window_id == obs.window_id
            && !prev.window_title.is_empty()
            && !obs.window_title.is_empty()
            && prev.window_title != obs.window_title
        {
            return SnapDecision::KeepArmed;
        }

        SnapDecision::SnapTo(prev.clone())
    }
}

pub fn normalize_app_name(app: &str) -> String {
    let trimmed = app.trim().to_ascii_lowercase();
    let no_exe = trimmed.strip_suffix(".exe").unwrap_or(&trimmed);
    no_exe.rsplit('.').next().unwrap_or(no_exe).to_string()
}

pub fn is_browser_app(app_name: &str) -> bool {
    let norm = normalize_app_name(app_name);
    matches!(
        norm.as_str(),
        "chrome"
            | "google-chrome"
            | "msedge"
            | "microsoft-edge"
            | "firefox"
            | "firefox_firefox"
            | "navigator"
            | "brave"
            | "brave-browser"
            | "opera"
            | "vivaldi"
            | "arc"
            | "chromium"
            | "zen"
            | "zen-browser"
            | "iexplore"
            | "epiphany"
            | "falkon"
    )
}

pub fn is_terminal_or_editor_app(app_name: &str) -> bool {
    let norm = normalize_app_name(app_name);
    matches!(
        norm.as_str(),
        "windowsterminal"
            | "wt"
            | "powershell"
            | "pwsh"
            | "cmd"
            | "alacritty"
            | "wezterm"
            | "wezterm-gui"
            | "kitty"
            | "ghostty"
            | "ptyxis"
            | "ptyxis-agent"
            | "blackbox"
            | "warp"
            | "foot"
            | "konsole"
            | "gnome-terminal"
            | "gnome-terminal-server"
            | "terminal"
            | "xterm"
            | "terminator"
            | "tilix"
            | "hyper"
            | "tabby"
            | "code"
            | "cursor"
            | "windsurf"
            | "zed"
            | "neovide"
            | "idea64"
            | "pycharm64"
            | "clion64"
            | "goland64"
            | "webstorm64"
            | "rustrover64"
            | "lapis"
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BeadFrame {
    pub head: (f32, f32),
    pub beads: Vec<(f32, f32)>,
    pub trail: Vec<(f32, f32)>,
}

/// Sample a point on `rect` perimeter clockwise starting from top-center (`u = 0.0`).
pub fn rounded_rect_point(rect: RectF, raw_radius: f32, raw_u: f32) -> (f32, f32) {
    let x = rect.x;
    let y = rect.y;
    let u = raw_u.rem_euclid(1.0);
    let w = rect.width.max(1.0);
    let h = rect.height.max(1.0);
    let r = raw_radius.clamp(0.0, w.min(h) * 0.5);

    let flat_w = (w - 2.0 * r).max(0.0);
    let flat_h = (h - 2.0 * r).max(0.0);
    let quarter_arc = 0.5 * PI * r;
    let perimeter = (2.0 * flat_w + 2.0 * flat_h + 4.0 * quarter_arc).max(1e-3);

    let mut dist = u * perimeter;
    let min_x = x;
    let max_x = x + w;
    let min_y = y;
    let max_y = y + h;
    let mid_x = x + w * 0.5;
    let half_top = flat_w * 0.5;

    if dist <= half_top {
        return (mid_x + dist, min_y);
    }
    dist -= half_top;

    if dist <= quarter_arc && r > 0.0 {
        let theta = -0.5 * PI + (dist / quarter_arc) * (0.5 * PI);
        return (max_x - r + theta.cos() * r, min_y + r + theta.sin() * r);
    }
    dist -= quarter_arc;

    if dist <= flat_h {
        return (max_x, min_y + r + dist);
    }
    dist -= flat_h;

    if dist <= quarter_arc && r > 0.0 {
        let theta = (dist / quarter_arc) * (0.5 * PI);
        return (max_x - r + theta.cos() * r, max_y - r + theta.sin() * r);
    }
    dist -= quarter_arc;

    if dist <= flat_w {
        return (max_x - r - dist, max_y);
    }
    dist -= flat_w;

    if dist <= quarter_arc && r > 0.0 {
        let theta = 0.5 * PI + (dist / quarter_arc) * (0.5 * PI);
        return (min_x + r + theta.cos() * r, max_y - r + theta.sin() * r);
    }
    dist -= quarter_arc;

    if dist <= flat_h {
        return (min_x, max_y - r - dist);
    }
    dist -= flat_h;

    if dist <= quarter_arc && r > 0.0 {
        let theta = PI + (dist / quarter_arc) * (0.5 * PI);
        return (min_x + r + theta.cos() * r, min_y + r + theta.sin() * r);
    }
    dist -= quarter_arc;

    (min_x + r + dist.min(half_top), min_y)
}

pub fn bead_frame(
    rect: RectF,
    corner_radius: f32,
    phase: f32,
    trail_steps: usize,
    bead_count: usize,
) -> BeadFrame {
    let head = rounded_rect_point(rect, corner_radius, phase);
    let arc_span = 0.16;
    let trail = (1..=trail_steps)
        .map(|s| {
            let frac = phase - (s as f32 / trail_steps.max(1) as f32) * arc_span;
            rounded_rect_point(rect, corner_radius, frac)
        })
        .collect();
    let beads = (0..bead_count)
        .map(|i| {
            let frac = phase - (i as f32) * 0.032;
            rounded_rect_point(rect, corner_radius, frac)
        })
        .collect();
    BeadFrame { head, beads, trail }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn textbox_obs(app: &str, pid: u32, wid: isize, title: &str, t: u64) -> FocusObservation {
        FocusObservation {
            pid,
            app: app.into(),
            window_id: wid,
            focus_id: wid + 1,
            window_title: title.into(),
            is_browser: is_browser_app(app),
            is_own_process: false,
            kind: ControlKind::TextInput,
            rect: Some(ScreenRect {
                x: 120,
                y: 540,
                width: 480,
                height: 80,
            }),
            observed_at_ms: t,
            token: Some("uia:edit".into()),
        }
    }

    #[test]
    fn browser_click_after_textbox_auto_snaps() {
        let mut tracker = TargetSnapTracker::new();
        let d1 = tracker.evaluate(textbox_obs("Cursor", 10, 100, "editor", 1_000), true);
        assert!(matches!(d1, SnapDecision::RememberCurrent(_)));

        let browser_obs = FocusObservation {
            pid: 20,
            app: "chrome.exe".into(),
            window_id: 200,
            focus_id: 201,
            window_title: "GitHub - Google Chrome".into(),
            is_browser: true,
            is_own_process: false,
            kind: ControlKind::NonEditableBrowser,
            rect: Some(ScreenRect {
                x: 0,
                y: 0,
                width: 1200,
                height: 900,
            }),
            observed_at_ms: 4_500,
            token: None,
        };
        match tracker.evaluate(browser_obs, true) {
            SnapDecision::SnapTo(target) => {
                assert_eq!(target.pid, 10);
                assert_eq!(target.app, "Cursor");
                assert_eq!(target.window_id, 100);
            }
            other => panic!("expected SnapTo, got {other:?}"),
        }
    }

    #[test]
    fn editable_input_in_browser_updates_instead_of_overriding() {
        let mut tracker = TargetSnapTracker::new();
        tracker.evaluate(textbox_obs("Notepad.exe", 10, 100, "notes", 1_000), true);
        let search = textbox_obs("msedge.exe", 20, 200, "Search", 2_000);
        match tracker.evaluate(search, true) {
            SnapDecision::RememberCurrent(t) => assert_eq!(t.pid, 20),
            other => panic!("expected RememberCurrent, got {other:?}"),
        }
    }

    #[test]
    fn switching_browser_tab_does_not_snap_detached_node() {
        let mut tracker = TargetSnapTracker::new();
        tracker.evaluate(
            textbox_obs("chrome", 20, 200, "Claude - Chrome", 1_000),
            true,
        );
        let tab2 = FocusObservation {
            pid: 20,
            app: "chrome".into(),
            window_id: 200,
            focus_id: 201,
            window_title: "Docs - Chrome".into(),
            is_browser: true,
            is_own_process: false,
            kind: ControlKind::NonEditableBrowser,
            rect: None,
            observed_at_ms: 3_000,
            token: None,
        };
        assert_eq!(tracker.evaluate(tab2, true), SnapDecision::KeepArmed);
    }

    #[test]
    fn password_clears_and_expired_or_dead_target_never_snaps() {
        let mut tracker = TargetSnapTracker::new();
        tracker.evaluate(textbox_obs("Slack", 10, 100, "chat", 1_000), true);
        let expired = FocusObservation {
            pid: 20,
            app: "firefox".into(),
            window_id: 300,
            focus_id: 301,
            window_title: "Article".into(),
            is_browser: true,
            is_own_process: false,
            kind: ControlKind::NonEditableBrowser,
            rect: None,
            observed_at_ms: 1_000 + MAX_TARGET_AGE_MS + 1,
            token: None,
        };
        assert_eq!(tracker.evaluate(expired, true), SnapDecision::KeepArmed);

        let closed = FocusObservation {
            observed_at_ms: 5_000,
            ..FocusObservation {
                pid: 20,
                app: "firefox".into(),
                window_id: 300,
                focus_id: 301,
                window_title: "Article".into(),
                is_browser: true,
                is_own_process: false,
                kind: ControlKind::NonEditableBrowser,
                rect: None,
                observed_at_ms: 5_000,
                token: None,
            }
        };
        assert_eq!(tracker.evaluate(closed, false), SnapDecision::KeepArmed);

        let pw = FocusObservation {
            kind: ControlKind::Secure,
            ..textbox_obs("1Password", 30, 400, "Unlock", 6_000)
        };
        assert_eq!(tracker.evaluate(pw, true), SnapDecision::Clear);
        assert!(tracker.remembered().is_none());
    }

    #[test]
    fn rounded_rect_bead_orbit_is_continuous_and_bounded() {
        let rect = RectF {
            x: 20.0,
            y: 30.0,
            width: 300.0,
            height: 70.0,
        };
        let frame = bead_frame(rect, 10.0, 0.0, 20, 4);
        assert_eq!(frame.beads.len(), 4);
        assert_eq!(frame.trail.len(), 20);
        let p0 = rounded_rect_point(rect, 10.0, 0.0);
        let p1 = rounded_rect_point(rect, 10.0, 1.0);
        assert!((p0.0 - p1.0).abs() < 0.05 && (p0.1 - p1.1).abs() < 0.05);
        for (px, py) in std::iter::once(frame.head)
            .chain(frame.beads)
            .chain(frame.trail)
        {
            assert!((19.5..=320.5).contains(&px), "x out of bounds: {px}");
            assert!((29.5..=100.5).contains(&py), "y out of bounds: {py}");
        }
    }
}
