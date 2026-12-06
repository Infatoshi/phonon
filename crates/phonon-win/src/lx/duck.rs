//! Smooth macOS-style PipeWire / PulseAudio background audio ducking.
//!
//! Mirrors `macos/Sources/AudioDucker.swift`:
//! - Moves volume in decibels (PipeWire cubic slider `dB = 60 * log10(v)`) along a
//!   `smootherstep` S-curve (`6t^5 - 15t^4 + 10t^3`) so fades have no audible corners.
//! - Fades down `-15 dB` (`BackgroundAudio::Lower`, default) or to silence (`Mute`) over
//!   `0.3 s` at key-down, and fades back smoothly over `1.2 s` on key-up/stop/cancel.
//! - Preserves any manual volume adjustment the user makes mid-dictation.
//! - Saves restore state to disk (`duck-restore.json`) so a crash mid-dictation restores cleanly.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::paths;
use crate::settings::{BackgroundAudio, Settings};

const FADE_DOWN_SECS: f64 = 0.30;
const FADE_UP_SECS: f64 = 1.20;
const TICK_MS: u64 = 20;
const FLOOR_DB: f64 = -60.0;
const RESTORE_FILE: &str = "duck-restore.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Pactl,
    Wpctl,
}

#[derive(Default)]
struct State {
    mode: Option<BackgroundAudio>,
    original: Option<f64>,
    last_set: Option<f64>,
    ramp_gen: u64,
    backend: Option<Option<Backend>>,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();
static GEN: AtomicU64 = AtomicU64::new(1);

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

pub fn smootherstep(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

pub fn decibels_at(from_db: f64, to_db: f64, t: f64) -> f64 {
    from_db + (to_db - from_db) * smootherstep(t)
}

/// PipeWire / PulseAudio scalar slider uses cubic perceptual mapping (`v^3 = amp`).
pub fn scalar_to_db(v: f64) -> f64 {
    if v <= 0.001 {
        FLOOR_DB
    } else {
        (60.0 * v.log10()).max(FLOOR_DB)
    }
}

pub fn db_to_scalar(db: f64) -> f64 {
    if db <= FLOOR_DB {
        0.0
    } else {
        10.0_f64.powf(db / 60.0).clamp(0.0, 1.5)
    }
}

/// Parse normalized scalar volume (`0.0..1.5`) from `pactl get-sink-volume @DEFAULT_SINK@`.
pub fn parse_pactl_volume(stdout: &str) -> Option<f64> {
    for part in stdout.split('/') {
        let trimmed = part.trim();
        if let Some(pct) = trimmed.strip_suffix('%') {
            if let Ok(val) = pct.trim().parse::<f64>() {
                return Some((val / 100.0).clamp(0.0, 1.5));
            }
        }
    }
    None
}

/// Parse normalized scalar volume (`0.0..1.5`) from `wpctl get-volume @DEFAULT_AUDIO_SINK@`.
pub fn parse_wpctl_volume(stdout: &str) -> Option<f64> {
    let mut parts = stdout.split_whitespace();
    while let Some(tok) = parts.next() {
        if tok.eq_ignore_ascii_case("volume:") {
            let num = parts.next()?.trim();
            if let Ok(val) = num.parse::<f64>() {
                return Some(val.clamp(0.0, 1.5));
            }
        }
    }
    None
}

fn has_tool(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn detect_backend() -> Option<Backend> {
    let mut s = state().lock().ok()?;
    if let Some(cached) = s.backend {
        return cached;
    }
    let found = if has_tool("pactl") {
        Some(Backend::Pactl)
    } else if has_tool("wpctl") {
        Some(Backend::Wpctl)
    } else {
        None
    };
    s.backend = Some(found);
    found
}

fn get_volume(backend: Backend) -> Option<f64> {
    match backend {
        Backend::Pactl => {
            let out = Command::new("pactl")
                .args(["get-sink-volume", "@DEFAULT_SINK@"])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .ok()?;
            out.status
                .success()
                .then(|| parse_pactl_volume(&String::from_utf8_lossy(&out.stdout)))
                .flatten()
        }
        Backend::Wpctl => {
            let out = Command::new("wpctl")
                .args(["get-volume", "@DEFAULT_AUDIO_SINK@"])
                .stdin(Stdio::null())
                .stderr(Stdio::null())
                .output()
                .ok()?;
            out.status
                .success()
                .then(|| parse_wpctl_volume(&String::from_utf8_lossy(&out.stdout)))
                .flatten()
        }
    }
}

fn set_volume(backend: Backend, scalar: f64) {
    let clamped = scalar.clamp(0.0, 1.5);
    let _ = match backend {
        Backend::Pactl => {
            let pct = (clamped * 100.0).round() as u32;
            Command::new("pactl")
                .args(["set-sink-volume", "@DEFAULT_SINK@", &format!("{pct}%")])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
        }
        Backend::Wpctl => Command::new("wpctl")
            .args([
                "set-volume",
                "@DEFAULT_AUDIO_SINK@",
                &format!("{clamped:.3}"),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status(),
    };
}

fn restore_path(root: &Path) -> PathBuf {
    root.join("runtime").join(RESTORE_FILE)
}

fn write_restore_file(root: &Path, volume: f64) {
    let p = restore_path(root);
    if let Some(parent) = p.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(p, serde_json::json!({ "volume": volume }).to_string());
}

fn clear_restore_file(root: &Path) {
    let _ = std::fs::remove_file(restore_path(root));
}

pub fn follow_settings() {
    let mode = Settings::load().background_audio();
    if let Ok(mut s) = state().lock() {
        s.mode = Some(mode);
    }
}

/// At startup: if Phonon crashed mid-dictation and left volume lowered, restore it cleanly.
pub fn recover_after_crash() {
    follow_settings();
    let root = paths::data_root();
    let path = restore_path(&root);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return;
    };
    let saved = serde_json::from_str::<serde_json::Value>(&raw)
        .ok()
        .and_then(|v| v.get("volume")?.as_f64());
    if let (Some(saved), Some(backend)) = (saved, detect_backend()) {
        if let Some(now) = get_volume(backend) {
            if now < saved - 0.01 {
                set_volume(backend, saved);
            }
        }
    }
    clear_restore_file(&root);
}

fn spawn_ramp(
    backend: Backend,
    gen_id: u64,
    from_db: f64,
    to_db: f64,
    end_scalar: f64,
    duration_secs: f64,
    clear_on_finish: bool,
) {
    let root = paths::data_root();
    std::thread::Builder::new()
        .name("phonon-duck".into())
        .spawn(move || {
            let started = Instant::now();
            let mut prev_written: Option<f64> = None;
            loop {
                {
                    let Ok(s) = state().lock() else { return };
                    if s.ramp_gen != gen_id {
                        return;
                    }
                }
                let f = (started.elapsed().as_secs_f64() / duration_secs.max(1e-4)).min(1.0);
                let v = if f >= 1.0 {
                    end_scalar
                } else {
                    db_to_scalar(decibels_at(from_db, to_db, f).max(FLOOR_DB))
                };
                let significant = prev_written.is_none_or(|p| (p - v).abs() > 0.004);
                if f >= 1.0 || significant {
                    set_volume(backend, v);
                    prev_written = Some(v);
                    if let Ok(mut s) = state().lock() {
                        if s.ramp_gen != gen_id {
                            return;
                        }
                        s.last_set = Some(v);
                    }
                }
                if f >= 1.0 {
                    if clear_on_finish {
                        if let Ok(mut s) = state().lock() {
                            if s.ramp_gen == gen_id {
                                s.original = None;
                                s.last_set = None;
                            }
                        }
                        clear_restore_file(&root);
                    }
                    return;
                }
                std::thread::sleep(Duration::from_millis(TICK_MS));
            }
        })
        .ok();
}

/// Smoothly lower background audio when dictation starts. Non-blocking.
pub fn start() {
    let mode = {
        let Ok(mut s) = state().lock() else { return };
        let m = s
            .mode
            .unwrap_or_else(|| Settings::load().background_audio());
        s.mode = Some(m);
        m
    };
    let Some(drop_db) = mode.drop_db() else {
        return;
    };
    let Some(backend) = detect_backend() else {
        return;
    };
    let Some(now) = get_volume(backend) else {
        return;
    };
    if now <= 0.01 {
        return;
    }

    let root = paths::data_root();
    let gen_id = GEN.fetch_add(1, Ordering::AcqRel) + 1;
    let base = {
        let Ok(mut s) = state().lock() else { return };
        let base = s.original.unwrap_or(now);
        s.original = Some(base);
        s.ramp_gen = gen_id;
        base
    };
    write_restore_file(&root, base);

    let from_db = scalar_to_db(now);
    let target_db = if drop_db.is_infinite() {
        FLOOR_DB
    } else {
        (scalar_to_db(base) + drop_db).max(FLOOR_DB)
    };
    let end_scalar = if drop_db.is_infinite() {
        0.0
    } else {
        db_to_scalar(target_db)
    };
    spawn_ramp(
        backend,
        gen_id,
        from_db,
        target_db,
        end_scalar,
        FADE_DOWN_SECS,
        false,
    );
}

/// Smoothly fade background audio back up on dictation release/stop/discard.
pub fn stop() {
    let Some(backend) = detect_backend() else {
        return;
    };
    let gen_id = GEN.fetch_add(1, Ordering::AcqRel) + 1;
    let (base, last_set) = {
        let Ok(mut s) = state().lock() else { return };
        let Some(base) = s.original else { return };
        s.ramp_gen = gen_id;
        (base, s.last_set)
    };
    let now = get_volume(backend).unwrap_or(base);
    if let Some(last) = last_set {
        // Respect manual user volume change made mid-dictation
        if (now - last).abs() > 0.03 {
            if let Ok(mut s) = state().lock() {
                if s.ramp_gen == gen_id {
                    s.original = None;
                    s.last_set = None;
                }
            }
            clear_restore_file(&paths::data_root());
            return;
        }
    }
    spawn_ramp(
        backend,
        gen_id,
        scalar_to_db(now),
        scalar_to_db(base),
        base,
        FADE_UP_SECS,
        true,
    );
}

/// Immediately restore original volume on daemon exit.
pub fn restore_now() {
    let gen_id = GEN.fetch_add(1, Ordering::AcqRel) + 1;
    let base = {
        let Ok(mut s) = state().lock() else { return };
        s.ramp_gen = gen_id;
        s.last_set = None;
        s.original.take()
    };
    if let (Some(base), Some(backend)) = (base, detect_backend()) {
        set_volume(backend, base);
    }
    clear_restore_file(&paths::data_root());
}

static DUCKED_GUARD: AtomicBool = AtomicBool::new(false);

/// Guard marking an active dictation so any early exit guarantees restore.
pub fn set_active(active: bool) {
    if active {
        if !DUCKED_GUARD.swap(true, Ordering::AcqRel) {
            start();
        }
    } else if DUCKED_GUARD.swap(false, Ordering::AcqRel) {
        stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pactl_and_wpctl_volumes() {
        let pactl_out = "Volume: front-left: 27524 /  42% / -22.61 dB,   front-right: 27524 /  42% / -22.61 dB\n";
        assert!((parse_pactl_volume(pactl_out).unwrap() - 0.42).abs() < 1e-4);
        assert!((parse_wpctl_volume("Volume: 0.42\n").unwrap() - 0.42).abs() < 1e-4);
        assert!((parse_wpctl_volume("Volume: 0.65 [MUTED]\n").unwrap() - 0.65).abs() < 1e-4);
    }

    #[test]
    fn smootherstep_and_cubic_db_curve_match_pipewire() {
        assert_eq!(smootherstep(0.0), 0.0);
        assert_eq!(smootherstep(0.5), 0.5);
        assert_eq!(smootherstep(1.0), 1.0);
        // 0.42 scalar on PipeWire maps cleanly near -22.61 dB, and -15 dB yields ~0.236
        let db = scalar_to_db(0.42);
        assert!((db - (-22.605)).abs() < 0.05, "db={db}");
        let lowered = db_to_scalar(db - 15.0);
        assert!((lowered - 0.236).abs() < 0.01, "lowered={lowered}");
    }
}
