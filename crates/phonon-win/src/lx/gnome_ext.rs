//! GNOME Shell 45-50 Wayland extension bridge (`phonon@phonon.sh`).
//!
//! Pure Wayland windows on GNOME do not appear in X11 `xprop`/`xdotool` queries, and
//! `org.gnome.Shell.Introspect` denies third-party apps. This module installs and enables a
//! lightweight ESM extension exposing `org.phonon.ShellBridge` on session D-Bus so Phonon can
//! read the active Wayland window (`wm_class`, `title`, `pid`, frame geometry) for per-app
//! writing modes and restore focus / render `TargetSnap` on native Wayland windows.

use std::path::PathBuf;
use std::process::Command;

use serde::Deserialize;

use crate::snap::{ControlKind, FocusObservation, ScreenRect};

pub const UUID: &str = "phonon@phonon.sh";
const BUS_NAME: &str = "org.phonon.ShellBridge";
const OBJ_PATH: &str = "/org/phonon/ShellBridge";
const IFACE: &str = "org.phonon.ShellBridge";

const METADATA_JSON: &str = r#"{
  "uuid": "phonon@phonon.sh",
  "name": "Phonon Wayland Bridge",
  "description": "Exposes focused Wayland window metadata and TargetSnap activation to Phonon.",
  "shell-version": ["45", "46", "47", "48", "49", "50"],
  "url": "https://github.com/Infatoshi/phonon"
}
"#;

const EXTENSION_JS: &str = r#"import Gio from 'gi://Gio';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import { Extension } from 'resource:///org/gnome/shell/extensions/extension.js';

const IFACE_XML = `
<node>
  <interface name="org.phonon.ShellBridge">
    <method name="GetFocusedWindow">
      <arg type="s" direction="out" name="info"/>
    </method>
    <method name="IsWindowAlive">
      <arg type="u" direction="in" name="id"/>
      <arg type="b" direction="out" name="alive"/>
    </method>
    <method name="ActivateWindow">
      <arg type="u" direction="in" name="id"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
  </interface>
</node>`;

export default class PhononBridgeExtension extends Extension {
    enable() {
        this._impl = {
            GetFocusedWindow: () => {
                const win = global.display.focus_window;
                if (!win) {
                    return JSON.stringify({ present: false });
                }
                const rect = win.get_frame_rect();
                const monIdx = win.get_monitor();
                const mon = Main.layoutManager.monitors?.[monIdx] ?? null;
                return JSON.stringify({
                    present: true,
                    id: win.get_id() >>> 0,
                    pid: win.get_pid(),
                    wm_class: win.get_wm_class() ?? '',
                    wm_class_instance: win.get_wm_class_instance() ?? '',
                    title: win.get_title() ?? '',
                    x: rect.x,
                    y: rect.y,
                    width: rect.width,
                    height: rect.height,
                    monitor_x: mon ? mon.x : 0,
                    monitor_y: mon ? mon.y : 0,
                    monitor_w: mon ? mon.width : 0,
                    monitor_h: mon ? mon.height : 0,
                    fullscreen: Boolean(win.is_fullscreen?.()),
                });
            },
            IsWindowAlive: (id) => {
                for (const actor of global.get_window_actors()) {
                    const win = actor.get_meta_window?.();
                    if (win && (win.get_id() >>> 0) === (id >>> 0)) {
                        return true;
                    }
                }
                return false;
            },
            ActivateWindow: (id) => {
                for (const actor of global.get_window_actors()) {
                    const win = actor.get_meta_window?.();
                    if (win && (win.get_id() >>> 0) === (id >>> 0)) {
                        win.activate(global.get_current_time());
                        return true;
                    }
                }
                return false;
            },
        };
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE_XML, this._impl);
        this._dbus.export(Gio.DBus.session, '/org/phonon/ShellBridge');
        this._nameId = Gio.bus_own_name(
            Gio.BusType.SESSION,
            'org.phonon.ShellBridge',
            Gio.BusNameOwnerFlags.ALLOW_REPLACEMENT | Gio.BusNameOwnerFlags.REPLACE,
            null,
            null,
            null
        );
    }

    disable() {
        if (this._dbus) {
            this._dbus.unexport();
            this._dbus = null;
        }
        if (this._nameId) {
            Gio.bus_unown_name(this._nameId);
            this._nameId = 0;
        }
        this._impl = null;
    }
}
"#;

#[derive(Debug, Deserialize)]
struct ShellWin {
    present: bool,
    #[serde(default)]
    id: u32,
    #[serde(default)]
    pid: i32,
    #[serde(default)]
    wm_class: String,
    #[serde(default)]
    wm_class_instance: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    x: i32,
    #[serde(default)]
    y: i32,
    #[serde(default)]
    width: i32,
    #[serde(default)]
    height: i32,
}

pub fn is_gnome_wayland() -> bool {
    let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
    wayland && desktop.to_ascii_lowercase().contains("gnome")
}

pub fn user_extension_dir() -> PathBuf {
    let data = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        .unwrap_or_else(|| PathBuf::from("."));
    data.join("gnome-shell/extensions").join(UUID)
}

/// Write `metadata.json` and `extension.js` into the user extensions directory and enable it
/// if on GNOME Wayland. Safe to call on every launch (no-ops when already up-to-date).
pub fn ensure_installed() {
    if !is_gnome_wayland() {
        return;
    }
    let dir = user_extension_dir();
    let _ = std::fs::create_dir_all(&dir);
    write_if_changed(&dir.join("metadata.json"), METADATA_JSON);
    write_if_changed(&dir.join("extension.js"), EXTENSION_JS);
    let _ = Command::new("gnome-extensions")
        .args(["enable", UUID])
        .output();
}

fn write_if_changed(path: &std::path::Path, want: &str) {
    if std::fs::read_to_string(path).is_ok_and(|cur| cur == want) {
        return;
    }
    let _ = std::fs::write(path, want);
}

/// Whether the active GNOME Shell session currently hosts `org.phonon.ShellBridge`.
pub fn bridge_active() -> bool {
    Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            BUS_NAME,
            "--object-path",
            OBJ_PATH,
            "--method",
            "org.freedesktop.DBus.Peer.Ping",
        ])
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Unwrap gdbus single-tuple string output `('{"present":true,...}',)`.
pub fn unwrap_gdbus_string(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix("('")?.strip_suffix("',)")?;
    Some(inner.replace("\\'", "'").replace("\\\\", "\\"))
}

pub fn query_focused_window(
    scale: f32,
    classify: impl Fn(&str, &str) -> (bool, ControlKind),
) -> Option<FocusObservation> {
    let out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            BUS_NAME,
            "--object-path",
            OBJ_PATH,
            "--method",
            &format!("{IFACE}.GetFocusedWindow"),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let json = unwrap_gdbus_string(&text)?;
    let win: ShellWin = serde_json::from_str(&json).ok()?;
    if !win.present {
        return None;
    }
    let app = if !win.wm_class_instance.is_empty() {
        win.wm_class_instance
    } else {
        win.wm_class
    };
    let (is_browser, kind) = classify(&app, &win.title);
    let s = scale.max(1.0);
    let rect = if win.width > 0 && win.height > 0 {
        Some(ScreenRect {
            x: (win.x as f32 * s).round() as i32,
            y: (win.y as f32 * s).round() as i32,
            width: (win.width as f32 * s).round() as i32,
            height: (win.height as f32 * s).round() as i32,
        })
    } else {
        None
    };
    let pid = u32::try_from(win.pid).unwrap_or(0);
    let is_own_process = pid == std::process::id() || app.to_ascii_lowercase().contains("phonon");
    Some(FocusObservation {
        pid,
        app,
        window_id: win.id as isize,
        focus_id: win.id as isize,
        window_title: win.title,
        is_browser,
        is_own_process,
        kind,
        rect,
        observed_at_ms: 0,
        token: None,
    })
}

pub fn is_window_alive(window_id: u32) -> Option<bool> {
    let out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            BUS_NAME,
            "--object-path",
            OBJ_PATH,
            "--method",
            &format!("{IFACE}.IsWindowAlive"),
            &window_id.to_string(),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.contains("true"))
}

pub fn activate_window(window_id: u32) -> bool {
    Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            BUS_NAME,
            "--object-path",
            OBJ_PATH,
            "--method",
            &format!("{IFACE}.ActivateWindow"),
            &window_id.to_string(),
        ])
        .output()
        .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("true"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gdbus_json_tuple() {
        let raw = "('{\"present\":true,\"app\":\"ptyxis\"}',)\n";
        assert_eq!(
            unwrap_gdbus_string(raw).as_deref(),
            Some("{\"present\":true,\"app\":\"ptyxis\"}")
        );
    }

    #[test]
    fn bundled_extension_declares_gnome_45_through_50() {
        assert!(METADATA_JSON.contains("\"50\""));
        assert!(EXTENSION_JS.contains("org.phonon.ShellBridge"));
    }
}
