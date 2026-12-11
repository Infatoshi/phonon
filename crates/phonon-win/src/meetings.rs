//! Offline Meeting Notes storage, command bridge, and summarization helpers.
//!
//! Each recorded meeting lives in `<data_root>/meetings/<id>/` with `meta.json`,
//! `audio.wav`, and optional `transcript.txt` and `summary.md`. The settings UI and
//! resident daemon coordinate over `<data_root>/meeting-cmd.json` and
//! `<data_root>/meeting-status.json` so meeting capture, Parakeet transcription, and
//! RTX/CPU LLM cleanup reuse the already-resident models without extra RAM.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const DIR: &str = "meetings";
pub const CMD_FILE: &str = "meeting-cmd.json";
pub const STATUS_FILE: &str = "meeting-status.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MeetingMeta {
    pub id: String,
    pub title: String,
    pub created_unix_ms: u64,
    #[serde(default)]
    pub duration_s: f64,
    #[serde(default)]
    pub status: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeetingNote {
    pub meta: MeetingMeta,
    pub dir: PathBuf,
    pub has_audio: bool,
    pub transcript: Option<String>,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum MeetingCommand {
    Start,
    Stop,
    Transcribe { id: String },
    Summarize { id: String },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MeetingStatus {
    pub recording: bool,
    #[serde(default)]
    pub active_id: Option<String>,
    #[serde(default)]
    pub started_unix_ms: u64,
    #[serde(default)]
    pub busy: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
}

pub fn dir_in(root: &Path) -> PathBuf {
    root.join(DIR)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn create_folder_in(root: &Path, now_ms: u64, title: &str) -> Result<MeetingMeta> {
    let id = format!("meeting-{now_ms}");
    let dir = dir_in(root).join(&id);
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let meta = MeetingMeta {
        id,
        title: title.to_string(),
        created_unix_ms: now_ms,
        duration_s: 0.0,
        status: "Recording".to_string(),
    };
    save_meta(&dir, &meta)?;
    Ok(meta)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn save_meta(dir: &Path, meta: &MeetingMeta) -> Result<()> {
    let path = dir.join("meta.json");
    let json = serde_json::to_string_pretty(meta)?;
    fs::write(&path, format!("{json}\n")).with_context(|| format!("write {}", path.display()))
}

pub fn list_in(root: &Path) -> Vec<MeetingNote> {
    let base = dir_in(root);
    let Ok(entries) = fs::read_dir(&base) else {
        return Vec::new();
    };
    let mut notes = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let meta_path = dir.join("meta.json");
        let Ok(raw_meta) = fs::read_to_string(&meta_path) else {
            continue;
        };
        let Ok(meta) = serde_json::from_str::<MeetingMeta>(&raw_meta) else {
            continue;
        };
        let has_audio = dir.join("audio.wav").is_file();
        let transcript = fs::read_to_string(dir.join("transcript.txt"))
            .ok()
            .filter(|s| !s.trim().is_empty());
        let summary = fs::read_to_string(dir.join("summary.md"))
            .ok()
            .filter(|s| !s.trim().is_empty());
        notes.push(MeetingNote {
            meta,
            dir,
            has_audio,
            transcript,
            summary,
        });
    }
    notes.sort_by_key(|a| std::cmp::Reverse(a.meta.created_unix_ms));
    notes
}

pub fn delete_in(root: &Path, id: &str) -> Result<()> {
    let dir = dir_in(root).join(id);
    if dir.is_dir() {
        fs::remove_dir_all(&dir).with_context(|| format!("remove {}", dir.display()))?;
    }
    Ok(())
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn write_status_in(root: &Path, status: &MeetingStatus) {
    let _ = fs::create_dir_all(root);
    if let Ok(json) = serde_json::to_string_pretty(status) {
        let tmp = root.join(format!("{STATUS_FILE}.{}.tmp", std::process::id()));
        if fs::write(&tmp, format!("{json}\n")).is_ok() {
            let _ = fs::rename(&tmp, root.join(STATUS_FILE));
        }
    }
}

pub fn read_status_in(root: &Path) -> MeetingStatus {
    fs::read_to_string(root.join(STATUS_FILE))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn send_command_in(root: &Path, cmd: &MeetingCommand) -> Result<()> {
    fs::create_dir_all(root)?;
    let path = root.join(CMD_FILE);
    let tmp = root.join(format!("{CMD_FILE}.{}.tmp", std::process::id()));
    fs::write(&tmp, serde_json::to_string(cmd)?)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn take_command_in(root: &Path) -> Option<MeetingCommand> {
    let path = root.join(CMD_FILE);
    if !path.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&path).ok()?;
    let _ = fs::remove_file(&path);
    serde_json::from_str(&raw).ok()
}

/// Prompt for clean bullet-point offline meeting notes using the local llama-server.
pub fn summary_prompt(transcript: &str) -> String {
    let clipped: String = transcript.chars().take(12_000).collect();
    format!(
        "<|im_start|>system\n\
        Clean and summarize this meeting transcript into concise markdown notes with:\n\
        1) Key Decisions\n\
        2) Action Items\n\
        3) Summary\n\
        Stay strictly faithful to what was said.<|im_end|>\n\
        <|im_start|>user\n{clipped}<|im_end|>\n\
        <|im_start|>assistant\n<|thought|>\n</|thought|>\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_lists_and_deletes_meetings_in_reverse_chronological_order() {
        let root = std::env::temp_dir().join(format!("phonon-meetings-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let m1 = create_folder_in(&root, 1000, "Standup").unwrap();
        let m2 = create_folder_in(&root, 2000, "Design review").unwrap();
        fs::write(
            root.join(DIR).join(&m2.id).join("transcript.txt"),
            "We decided to ship Friday.",
        )
        .unwrap();

        let listed = list_in(&root);
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].meta.id, m2.id);
        assert_eq!(
            listed[0].transcript.as_deref(),
            Some("We decided to ship Friday.")
        );
        assert_eq!(listed[1].meta.id, m1.id);

        delete_in(&root, &m1.id).unwrap();
        assert_eq!(list_in(&root).len(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn command_round_trips_and_clears() {
        let root = std::env::temp_dir().join(format!("phonon-mcmd-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        send_command_in(
            &root,
            &MeetingCommand::Transcribe {
                id: "meeting-42".into(),
            },
        )
        .unwrap();
        assert_eq!(
            take_command_in(&root),
            Some(MeetingCommand::Transcribe {
                id: "meeting-42".into()
            })
        );
        assert_eq!(take_command_in(&root), None);
        let _ = fs::remove_dir_all(&root);
    }
}
