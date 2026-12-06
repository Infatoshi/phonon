//! Linux focus/textbox snap tracking and overlay coordination (`X11`, `Hyprland`, `AT-SPI2`).

use std::process::Command;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::snap::{
    is_browser_app, is_terminal_or_editor_app, ControlKind, FocusObservation, RememberedTarget,
    ScreenRect, SnapDecision, TargetSnapTracker,
};

#[derive(Debug, Clone)]
enum Msg {
    RecordingChanged(bool),
    ResolveForDictationStart(Sender<Option<RememberedTarget>>),
    PrepareForPaste(Sender<Option<RememberedTarget>>),
    DidFinishPaste(bool),
    CancelPass,
    Stop,
}

static TX: OnceLock<Mutex<Sender<Msg>>> = OnceLock::new();

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Start background focus tracking thread (no-op if already running).
pub fn start() {
    if TX.get().is_some() {
        return;
    }
    let (tx, rx) = mpsc::channel();
    if TX.set(Mutex::new(tx)).is_err() {
        return;
    }
    std::thread::spawn(move || worker_loop(rx));
}

pub fn stop() {
    send_msg(Msg::Stop);
}

pub fn set_recording(recording: bool) {
    send_msg(Msg::RecordingChanged(recording));
}

pub fn resolve_for_dictation_start() -> Option<RememberedTarget> {
    let (tx, rx) = mpsc::channel();
    send_msg(Msg::ResolveForDictationStart(tx));
    rx.recv_timeout(Duration::from_millis(350)).ok().flatten()
}

pub fn prepare_for_paste() -> Option<RememberedTarget> {
    let (tx, rx) = mpsc::channel();
    send_msg(Msg::PrepareForPaste(tx));
    let target = rx.recv_timeout(Duration::from_millis(350)).ok().flatten()?;
    if restore_focus(&target) {
        Some(target)
    } else {
        None
    }
}

pub fn did_finish_paste(succeeded: bool) {
    send_msg(Msg::DidFinishPaste(succeeded));
}

pub fn cancel_pass() {
    send_msg(Msg::CancelPass);
}

fn send_msg(msg: Msg) {
    if let Some(lock) = TX.get() {
        if let Ok(tx) = lock.lock() {
            let _ = tx.send(msg);
        }
    }
}

struct OverlayHandle {
    target_id: isize,
    rect: ScreenRect,
}

impl OverlayHandle {
    fn show(rect: ScreenRect, window_id: isize) -> Option<Self> {
        super::overlay::show_snap_ring(rect);
        Some(Self {
            target_id: window_id,
            rect,
        })
    }

    fn update(&mut self, rect: ScreenRect) {
        self.rect = rect;
        super::overlay::show_snap_ring(rect);
    }

    fn hide(self) {
        super::overlay::hide_snap_ring();
    }
}

fn worker_loop(rx: Receiver<Msg>) {
    let mut tracker = TargetSnapTracker::new();
    let mut recording = false;
    let mut active_snap: Option<RememberedTarget> = None;
    let mut overlay: Option<OverlayHandle> = None;
    let mut preview_deadline: Option<Instant> = None;
    let mut paste_pulse_deadline: Option<Instant> = None;
    let mut last_settings_check = Instant::now();
    let mut snap_enabled = crate::settings::Settings::load().target_snap();

    loop {
        if last_settings_check.elapsed() >= Duration::from_secs(1) {
            last_settings_check = Instant::now();
            snap_enabled = crate::settings::Settings::load().target_snap();
            if !snap_enabled {
                active_snap = None;
                preview_deadline = None;
                if let Some(ov) = overlay.take() {
                    ov.hide();
                }
            }
        }
        let timeout = if recording || active_snap.is_some() || overlay.is_some() {
            Duration::from_millis(120)
        } else {
            Duration::from_millis(280)
        };
        match rx.recv_timeout(timeout) {
            Ok(Msg::Stop) => {
                if let Some(ov) = overlay.take() {
                    ov.hide();
                }
                break;
            }
            Ok(Msg::RecordingChanged(rec)) => {
                recording = rec;
                if !rec {
                    paste_pulse_deadline = None;
                }
            }
            Ok(Msg::ResolveForDictationStart(reply)) => {
                let snapped = if snap_enabled {
                    step_probe(&mut tracker)
                } else {
                    None
                };
                active_snap = snapped.clone();
                if let Some(ref target) = snapped {
                    preview_deadline = None;
                    show_or_update(&mut overlay, target.rect, target.window_id);
                }
                let _ = reply.send(snapped);
            }
            Ok(Msg::PrepareForPaste(reply)) => {
                let target = active_snap.take();
                let valid = target.filter(is_target_alive);
                let _ = reply.send(valid);
            }
            Ok(Msg::DidFinishPaste(ok)) => {
                active_snap = None;
                if ok {
                    if let Some(ov) = overlay.as_mut() {
                        let rect = tracker.remembered().map(|t| t.rect).unwrap_or(ScreenRect {
                            x: 0,
                            y: 0,
                            width: 200,
                            height: 60,
                        });
                        ov.update(rect);
                        paste_pulse_deadline = Some(Instant::now() + Duration::from_millis(450));
                        continue;
                    }
                }
                if let Some(ov) = overlay.take() {
                    ov.hide();
                }
            }
            Ok(Msg::CancelPass) => {
                active_snap = None;
                paste_pulse_deadline = None;
                if let Some(ov) = overlay.take() {
                    ov.hide();
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        if let Some(deadline) = paste_pulse_deadline {
            if Instant::now() >= deadline {
                paste_pulse_deadline = None;
                if let Some(ov) = overlay.take() {
                    ov.hide();
                }
            }
            continue;
        }

        if let Some(deadline) = preview_deadline {
            if !recording && active_snap.is_none() && Instant::now() >= deadline {
                preview_deadline = None;
                if let Some(ov) = overlay.take() {
                    ov.hide();
                }
            }
        }

        if !snap_enabled {
            continue;
        }

        if let Some(snapped) = step_probe(&mut tracker) {
            if recording {
                active_snap = Some(snapped.clone());
                preview_deadline = None;
                show_or_update(&mut overlay, snapped.rect, snapped.window_id);
            } else if active_snap.is_none() && overlay.is_none() {
                preview_deadline = Some(Instant::now() + Duration::from_millis(3500));
                show_or_update(&mut overlay, snapped.rect, snapped.window_id);
            }
        } else if !recording && active_snap.is_none() && preview_deadline.is_none() {
            if let Some(ov) = overlay.take() {
                ov.hide();
            }
        }
    }
}

fn show_or_update(overlay: &mut Option<OverlayHandle>, rect: ScreenRect, wid: isize) {
    if let Some(existing) = overlay.as_mut() {
        if existing.target_id == wid {
            existing.update(rect);
            return;
        }
    }
    if let Some(old) = overlay.take() {
        old.hide();
    }
    *overlay = OverlayHandle::show(rect, wid);
}

fn step_probe(tracker: &mut TargetSnapTracker) -> Option<RememberedTarget> {
    let obs = probe_active_window()?;
    let alive = tracker.remembered().is_some_and(is_target_alive);
    match tracker.evaluate(obs, alive) {
        SnapDecision::SnapTo(target) => Some(target),
        _ => None,
    }
}

/// Probe active window & geometry on GNOME Shell (`ShellBridge`), Hyprland, or X11.
/// Returns `None` when headless/unavailable.
pub fn probe_active_window() -> Option<FocusObservation> {
    if super::gnome_ext::is_gnome_wayland() {
        let scale = super::overlay::probe_primary_monitor().scale;
        if let Some(mut obs) = super::gnome_ext::query_focused_window(scale, |app, _title| {
            let browser = is_browser_app(app);
            (browser, classify_linux_focus(app, browser))
        }) {
            obs.observed_at_ms = now_ms();
            obs.token = Some(format!("gnome:{}", obs.window_id));
            return Some(obs);
        }
    }
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Some(obs) = probe_hyprland() {
            return Some(obs);
        }
    }
    if std::env::var_os("DISPLAY").is_some() {
        return probe_x11();
    }
    None
}

fn probe_hyprland() -> Option<FocusObservation> {
    let out = Command::new("hyprctl")
        .args(["activewindow", "-j"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
    let app = v
        .get("class")
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_string();
    if app.is_empty() {
        return None;
    }
    let title = v
        .get("title")
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_string();
    let pid = v.get("pid").and_then(|n| n.as_u64()).unwrap_or(0) as u32;
    let addr_hex = v.get("address").and_then(|s| s.as_str()).unwrap_or("");
    let wid = isize::from_str_radix(addr_hex.trim_start_matches("0x"), 16).unwrap_or(0);
    let x = v
        .get("at")
        .and_then(|a| a.get(0))
        .and_then(|n| n.as_i64())
        .unwrap_or(0) as i32;
    let y = v
        .get("at")
        .and_then(|a| a.get(1))
        .and_then(|n| n.as_i64())
        .unwrap_or(0) as i32;
    let w = v
        .get("size")
        .and_then(|a| a.get(0))
        .and_then(|n| n.as_i64())
        .unwrap_or(0) as i32;
    let h = v
        .get("size")
        .and_then(|a| a.get(1))
        .and_then(|n| n.as_i64())
        .unwrap_or(0) as i32;
    let rect = ScreenRect {
        x,
        y,
        width: w,
        height: h,
    };
    let is_own = pid != 0 && pid == std::process::id();
    let browser = is_browser_app(&app);
    let kind = classify_linux_focus(&app, browser);
    Some(FocusObservation {
        pid,
        app,
        window_id: wid,
        focus_id: wid,
        window_title: title,
        is_browser: browser,
        is_own_process: is_own,
        kind,
        rect: rect.is_valid().then_some(rect),
        observed_at_ms: now_ms(),
        token: (!addr_hex.is_empty()).then(|| addr_hex.to_string()),
    })
}

fn probe_x11() -> Option<FocusObservation> {
    let root = Command::new("xprop")
        .args(["-root", "_NET_ACTIVE_WINDOW"])
        .output()
        .ok()?;
    let root_txt = String::from_utf8_lossy(&root.stdout);
    let id_str = root_txt
        .split_whitespace()
        .last()
        .filter(|s| s.starts_with("0x"))?;
    let wid = isize::from_str_radix(id_str.trim_start_matches("0x"), 16).ok()?;
    if wid == 0 {
        return None;
    }

    let props = Command::new("xprop")
        .args(["-id", id_str, "WM_CLASS", "_NET_WM_NAME", "_NET_WM_PID"])
        .output()
        .ok()?;
    let props_txt = String::from_utf8_lossy(&props.stdout);
    let mut app = String::new();
    let mut title = String::new();
    let mut pid: u32 = 0;
    for line in props_txt.lines() {
        if line.starts_with("WM_CLASS") {
            if let Some(name) = line.rsplit('"').nth(1) {
                app = name.to_string();
            }
        } else if line.starts_with("_NET_WM_NAME") {
            if let Some(t) = line.split('"').nth(1) {
                title = t.to_string();
            }
        } else if line.starts_with("_NET_WM_PID") {
            if let Some(p) = line
                .split('=')
                .nth(1)
                .and_then(|s| s.trim().parse::<u32>().ok())
            {
                pid = p;
            }
        }
    }
    if app.is_empty() {
        return None;
    }

    let rect = query_x11_window_rect(id_str);
    let is_own = pid != 0 && pid == std::process::id();
    let browser = is_browser_app(&app);
    let kind = classify_linux_focus(&app, browser);
    Some(FocusObservation {
        pid,
        app,
        window_id: wid,
        focus_id: wid,
        window_title: title,
        is_browser: browser,
        is_own_process: is_own,
        kind,
        rect,
        observed_at_ms: now_ms(),
        token: Some(id_str.to_string()),
    })
}

fn query_x11_window_rect(id_str: &str) -> Option<ScreenRect> {
    let out = Command::new("xdotool")
        .args(["getwindowgeometry", "--shell", id_str])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_xdotool_geometry(&String::from_utf8_lossy(&out.stdout))
}

pub fn parse_xdotool_geometry(text: &str) -> Option<ScreenRect> {
    let mut x = None;
    let mut y = None;
    let mut w = None;
    let mut h = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let Ok(val) = v.trim().parse::<i32>() else {
            continue;
        };
        match k.trim() {
            "X" => x = Some(val),
            "Y" => y = Some(val),
            "WIDTH" => w = Some(val),
            "HEIGHT" => h = Some(val),
            _ => {}
        }
    }
    let rect = ScreenRect {
        x: x?,
        y: y?,
        width: w?,
        height: h?,
    };
    rect.is_valid().then_some(rect)
}

fn classify_linux_focus(app: &str, browser: bool) -> ControlKind {
    if browser {
        ControlKind::NonEditableBrowser
    } else if is_terminal_or_editor_app(app) {
        ControlKind::TerminalOrEditor
    } else {
        // Native GUI note/chat apps (Slack, Obsidian, LibreOffice, etc.) expose editable
        // fields across X11/Wayland without AT-SPI enabled by default.
        let lower = app.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "slack"
                | "discord"
                | "telegramdesktop"
                | "telegram-desktop"
                | "thunderbird"
                | "mailspring"
                | "mattermost"
                | "zulip"
                | "beeper"
                | "element"
                | "obsidian"
                | "gedit"
                | "kate"
                | "geany"
                | "sublime_text"
                | "gnome-text-editor"
                | "mousepad"
                | "libreoffice"
        ) {
            ControlKind::TextInput
        } else {
            ControlKind::OtherNonEditable
        }
    }
}

pub fn is_target_alive(target: &RememberedTarget) -> bool {
    if target.pid != 0 {
        let proc_dir = std::path::PathBuf::from(format!("/proc/{}", target.pid));
        if !proc_dir.exists() {
            return false;
        }
    }
    if let Some(tok) = target.token.as_deref() {
        if let Some(id_str) = tok.strip_prefix("gnome:") {
            if let Ok(id) = id_str.parse::<u32>() {
                if let Some(alive) = super::gnome_ext::is_window_alive(id) {
                    return alive;
                }
            }
        }
        if std::env::var_os("DISPLAY").is_some() && tok.starts_with("0x") {
            let out = Command::new("xprop")
                .args(["-id", tok, "WM_CLASS"])
                .output();
            return out.is_ok_and(|o| o.status.success());
        }
    }
    target.rect.is_valid()
}

pub fn restore_focus(target: &RememberedTarget) -> bool {
    if !is_target_alive(target) {
        return false;
    }
    if let Some(tok) = target.token.as_deref() {
        if let Some(id_str) = tok.strip_prefix("gnome:") {
            if let Ok(id) = id_str.parse::<u32>() {
                if super::gnome_ext::activate_window(id) {
                    std::thread::sleep(Duration::from_millis(60));
                    return true;
                }
            }
        }
    }
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Some(tok) = target.token.as_deref() {
            let ok = Command::new("hyprctl")
                .args(["dispatch", "focuswindow", &format!("address:{tok}")])
                .status()
                .is_ok_and(|s| s.success());
            if ok {
                std::thread::sleep(Duration::from_millis(60));
                return true;
            }
        }
    }
    if std::env::var_os("DISPLAY").is_some() {
        let target_arg = target
            .token
            .clone()
            .unwrap_or_else(|| target.window_id.to_string());
        let ok = Command::new("xdotool")
            .args(["windowactivate", "--sync", &target_arg])
            .status()
            .is_ok_and(|s| s.success());
        if ok {
            std::thread::sleep(Duration::from_millis(60));
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xdotool_shell_geometry() {
        let sample = "WINDOW=54525955\nX=128\nY=240\nWIDTH=840\nHEIGHT=520\nSCREEN=0\n";
        assert_eq!(
            parse_xdotool_geometry(sample),
            Some(ScreenRect {
                x: 128,
                y: 240,
                width: 840,
                height: 520,
            })
        );
    }

    #[test]
    fn classifies_linux_browsers_vs_editors() {
        assert_eq!(
            classify_linux_focus("google-chrome", true),
            ControlKind::NonEditableBrowser
        );
        assert_eq!(
            classify_linux_focus("ghostty", false),
            ControlKind::TerminalOrEditor
        );
        assert_eq!(
            classify_linux_focus("cursor", false),
            ControlKind::TerminalOrEditor
        );
        assert_eq!(classify_linux_focus("slack", false), ControlKind::TextInput);
    }
}
