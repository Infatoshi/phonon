//! Tactile start and stop audio cues on Linux (`assets/record_start.wav`, `assets/record_stop.wav`).
//!
//! Embedded directly in the binary so first-run and upgrades need no extra asset
//! packaging. The two small WAV files are materialized once at startup under
//! `<data_root>/runtime/` and played asynchronously without blocking the hotkey thread.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::paths;
use crate::settings::Settings;

const START_WAV: &[u8] = include_bytes!("../../../../assets/record_start.wav");
const STOP_WAV: &[u8] = include_bytes!("../../../../assets/record_stop.wav");

/// Volume matching macOS `CueSounds` (`player.volume = 0.55`).
const PAPLAY_VOLUME: &str = "36045";
const PWPLAY_VOLUME: &str = "0.55";

static ENABLED: AtomicBool = AtomicBool::new(false);
static CUES: OnceLock<Option<CueFiles>> = OnceLock::new();

#[derive(Debug, Clone)]
struct CueFiles {
    player: &'static str,
    start: PathBuf,
    stop: PathBuf,
}

fn find_player() -> Option<&'static str> {
    ["paplay", "pw-play", "aplay"]
        .into_iter()
        .find(|&candidate| {
            Command::new("which")
                .arg(candidate)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
}

fn write_if_stale(path: &PathBuf, bytes: &[u8]) -> std::io::Result<()> {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() == bytes.len() as u64 {
            return Ok(());
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)
}

fn ensure_cues() -> Option<CueFiles> {
    let player = find_player()?;
    let dir = paths::data_root().join("runtime");
    let start = dir.join("cue_record_start.wav");
    let stop = dir.join("cue_record_stop.wav");
    if write_if_stale(&start, START_WAV).is_err() || write_if_stale(&stop, STOP_WAV).is_err() {
        return None;
    }
    Some(CueFiles {
        player,
        start,
        stop,
    })
}

/// Prepare audio cue files and sync setting once at startup.
pub fn prepare() {
    follow_settings();
    let _ = CUES.get_or_init(ensure_cues);
}

/// Refresh whether audio cues are enabled from `settings.json`.
pub fn follow_settings() {
    ENABLED.store(Settings::load().sound_feedback(), Ordering::Relaxed);
}

pub fn play_start() {
    play(true);
}

pub fn play_stop() {
    play(false);
}

fn play(is_start: bool) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let Some(cues) = CUES.get_or_init(ensure_cues).as_ref() else {
        return;
    };
    let path = if is_start { &cues.start } else { &cues.stop };
    let mut cmd = Command::new(cues.player);
    match cues.player {
        "paplay" => {
            cmd.args(["--volume", PAPLAY_VOLUME]);
        }
        "pw-play" => {
            cmd.args(["--volume", PWPLAY_VOLUME]);
        }
        _ => {
            cmd.arg("-q");
        }
    }
    cmd.arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Ok(mut child) = cmd.spawn() {
        std::thread::spawn(move || {
            let _ = child.wait();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cue_wavs_are_valid_riff_headers() {
        assert!(START_WAV.len() > 44);
        assert_eq!(&START_WAV[0..4], b"RIFF");
        assert!(STOP_WAV.len() > 44);
        assert_eq!(&STOP_WAV[0..4], b"RIFF");
    }
}
