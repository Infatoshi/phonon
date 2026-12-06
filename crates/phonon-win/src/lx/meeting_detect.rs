//! Automatic meeting / call detection for Linux (PipeWire + focused window).
//!
//! Mirrors macOS `MeetingDetection.swift` + `MeetingPromptPolicy`:
//! inspects active PipeWire/PulseAudio capture (`pactl list source-outputs`)
//! and playback (`pactl list sink-inputs`) streams plus the focused window
//! class/title to identify conferencing apps and browser call tabs.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::process::Command;
use std::time::{Duration, Instant};

use crate::settings::{MeetingMode, MeetingRule, Settings};

const QUIET_AFTER_DECLINE: Duration = Duration::from_secs(30 * 60);
const CALL_END_GAP: Duration = Duration::from_secs(2 * 60);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioStreamInfo {
    pub pid: Option<u32>,
    pub binary: String,
    pub app_name: String,
    pub media_name: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AudioSnapshot {
    pub inputs: Vec<AudioStreamInfo>,
    pub outputs: Vec<AudioStreamInfo>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FocusedContext {
    pub app: String,
    pub title: String,
    pub pid: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeetingCandidate {
    /// Human-friendly label shown in the popup card and default note title.
    pub meeting: String,
    /// Stable rule key stored in `settings.json` (`"zoom"`, `"meet.google.com"`, ...).
    pub rule_key: String,
    /// Process / binary / app identifier holding the call.
    pub app_id: String,
    /// Optional rich note title (`"Google Meet"`, `"Zoom Meeting"`, ...).
    pub note_title: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeetingDecision {
    RecordNow(MeetingCandidate),
    AskRule(MeetingCandidate),
    AskOnce(MeetingCandidate),
    Ignore,
}

const CALL_APPS: &[(&[&str], &str, &str)] = &[
    (&["zoom", "zoom.us", "us.zoom.xos"], "Zoom", "zoom"),
    (
        &["teams", "teams-for-linux", "ms-teams", "microsoft teams"],
        "Microsoft Teams",
        "teams",
    ),
    (&["webex", "ptwebex", "cisco.webex"], "Webex", "webex"),
    (&["around"], "Around", "around"),
    (&["bluejeans"], "BlueJeans", "bluejeans"),
    (&["goto", "gotomeeting"], "GoTo", "goto"),
    (&["ringcentral"], "RingCentral", "ringcentral"),
    (&["skype", "skypeforlinux"], "Skype", "skype"),
    (&["facetime"], "FaceTime", "facetime"),
];

/// Apps primarily used for text/voice messages that also host live voice calls.
/// Require BOTH mic input AND audio output before treating as a meeting so
/// asynchronous voice messages do not trigger call recording prompts.
const CHAT_APPS_WITH_CALLS: &[(&[&str], &str, &str)] = &[
    (&["slack", "slack-desktop"], "Slack", "slack"),
    (
        &[
            "discord",
            "discordcanary",
            "discordptb",
            "vesktop",
            "webcord",
        ],
        "Discord",
        "discord",
    ),
    (
        &["telegram", "telegram-desktop", "64gram"],
        "Telegram",
        "telegram",
    ),
    (&["signal", "signal-desktop"], "Signal", "signal"),
    (
        &["whatsapp", "whatsapp-for-linux", "wasistlos"],
        "WhatsApp",
        "whatsapp",
    ),
];

const BROWSER_BINS: &[&str] = &[
    "chrome",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "brave",
    "brave-browser",
    "firefox",
    "firefox-esr",
    "librewolf",
    "zen",
    "zen-bin",
    "vivaldi",
    "vivaldi-bin",
    "opera",
    "microsoft-edge",
    "msedge",
    "epiphany",
];

const CONFERENCE_SITES: &[(&[&str], &str, &str)] = &[
    (
        &["meet.google.com", "google meet", "meet - ", "meet – "],
        "Google Meet",
        "meet.google.com",
    ),
    (
        &["zoom.us", "zoomgov.com", "zoom meeting", "zoom workplace"],
        "Zoom",
        "zoom.us",
    ),
    (
        &["teams.microsoft.com", "teams.live.com", "microsoft teams"],
        "Microsoft Teams",
        "teams.microsoft.com",
    ),
    (
        &[
            "slack huddle",
            "huddle -",
            "huddle |",
            "/huddle/",
            "app.slack.com",
        ],
        "Slack",
        "slack.com",
    ),
    (
        &["discord.com/channels", "discord"],
        "Discord",
        "discord.com",
    ),
    (&["whereby.com", "whereby"], "Whereby", "whereby.com"),
    (
        &["meet.jit.si", "jitsi meet", "jitsi"],
        "Jitsi Meet",
        "meet.jit.si",
    ),
    (&["app.gather.town", "gather"], "Gather", "app.gather.town"),
    (&["webex.com", "webex"], "Webex", "webex.com"),
    (&["around.co"], "Around", "around.co"),
    (&["riverside.fm", "riverside"], "Riverside", "riverside.fm"),
    (
        &["app.chime.aws", "amazon chime"],
        "Amazon Chime",
        "app.chime.aws",
    ),
    (
        &["cleanfeed.net", "cleanfeed"],
        "Cleanfeed",
        "cleanfeed.net",
    ),
];

/// Parse `pactl list source-outputs` or `pactl list sink-inputs` stdout into stream records.
pub fn parse_pactl_streams(text: &str, own_pid: u32) -> Vec<AudioStreamInfo> {
    let mut out = Vec::new();
    let mut cur: Option<AudioStreamInfo> = None;

    let flush = |cur: &mut Option<AudioStreamInfo>, out: &mut Vec<AudioStreamInfo>| {
        if let Some(info) = cur.take() {
            if should_ignore_stream(&info, own_pid) {
                return;
            }
            if !info.binary.is_empty() || !info.app_name.is_empty() {
                out.push(info);
            }
        }
    };

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("Source Output #") || trimmed.starts_with("Sink Input #") {
            flush(&mut cur, &mut out);
            cur = Some(AudioStreamInfo {
                pid: None,
                binary: String::new(),
                app_name: String::new(),
                media_name: String::new(),
            });
            continue;
        }
        let Some(info) = cur.as_mut() else {
            continue;
        };
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').to_string();
            match key {
                "application.process.id" => {
                    info.pid = val.parse::<u32>().ok();
                }
                "application.process.binary" => {
                    info.binary = val;
                }
                "application.name" => {
                    info.app_name = val;
                }
                "media.name" => {
                    info.media_name = val;
                }
                _ => {}
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

fn should_ignore_stream(info: &AudioStreamInfo, own_pid: u32) -> bool {
    if info.pid == Some(own_pid) {
        return true;
    }
    let bin = info.binary.to_ascii_lowercase();
    let app = info.app_name.to_ascii_lowercase();
    let media = info.media_name.to_ascii_lowercase();
    if bin.contains("phonon") || app.contains("phonon") {
        return true;
    }
    // Filter Phonon's own PipeWire helper subprocesses (`pw-record`, `parecord`)
    // plus desktop shell noise monitors (`pavucontrol`, `gnome-settings-daemon`).
    matches!(
        bin.as_str(),
        "pw-record" | "parecord" | "pacat" | "pavucontrol" | "gnome-control-center"
    ) || media.contains("peak detect")
}

/// Capture a live PipeWire/PulseAudio snapshot via `pactl`.
pub fn live_audio_snapshot() -> AudioSnapshot {
    let own_pid = std::process::id();
    let inputs = Command::new("pactl")
        .args(["list", "source-outputs"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_pactl_streams(&String::from_utf8_lossy(&o.stdout), own_pid))
        .unwrap_or_default();
    let outputs = Command::new("pactl")
        .args(["list", "sink-inputs"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| parse_pactl_streams(&String::from_utf8_lossy(&o.stdout), own_pid))
        .unwrap_or_default();
    AudioSnapshot { inputs, outputs }
}

/// Read the currently focused window via GNOME ShellBridge, falling back to `xprop` on X11.
pub fn live_focused_context() -> Option<FocusedContext> {
    if let Some(obs) = crate::lx::gnome_ext::query_focused_window(1.0, |app, title| {
        let b = is_browser_token(app);
        let _ = title;
        (b, crate::snap::ControlKind::OtherNonEditable)
    }) {
        return Some(FocusedContext {
            app: obs.app,
            title: obs.window_title,
            pid: if obs.pid > 0 { Some(obs.pid) } else { None },
        });
    }
    query_x11_focused_window()
}

fn query_x11_focused_window() -> Option<FocusedContext> {
    let active = Command::new("xprop")
        .args(["-root", "_NET_ACTIVE_WINDOW"])
        .output()
        .ok()?;
    if !active.status.success() {
        return None;
    }
    let active_text = String::from_utf8_lossy(&active.stdout);
    let win_id = active_text
        .split_whitespace()
        .last()
        .filter(|s| s.starts_with("0x") && *s != "0x0")?;
    let props = Command::new("xprop")
        .args([
            "-id",
            win_id,
            "WM_CLASS",
            "_NET_WM_NAME",
            "WM_NAME",
            "_NET_WM_PID",
        ])
        .output()
        .ok()?;
    if !props.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&props.stdout);
    let mut app = String::new();
    let mut title = String::new();
    let mut pid = None;
    for line in text.lines() {
        if line.starts_with("WM_CLASS") {
            if let Some(last) = line.split('"').nth(3).or_else(|| line.split('"').nth(1)) {
                app = last.to_string();
            }
        } else if line.starts_with("_NET_WM_NAME")
            || (line.starts_with("WM_NAME") && title.is_empty())
        {
            if let Some((_, rhs)) = line.split_once('=') {
                title = rhs.trim().trim_matches('"').to_string();
            }
        } else if line.starts_with("_NET_WM_PID") {
            if let Some((_, rhs)) = line.split_once('=') {
                pid = rhs.trim().parse::<u32>().ok();
            }
        }
    }
    if app.is_empty() && title.is_empty() {
        return None;
    }
    Some(FocusedContext { app, title, pid })
}

fn is_browser_token(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    BROWSER_BINS
        .iter()
        .any(|b| lower == *b || lower.contains(b))
}

fn match_stream_table(
    stream: &AudioStreamInfo,
    table: &[(&[&str], &str, &str)],
) -> Option<(String, String)> {
    let bin = stream.binary.trim().to_ascii_lowercase();
    let app = stream.app_name.trim().to_ascii_lowercase();
    for (needles, display, rule_key) in table {
        if needles
            .iter()
            .any(|n| bin == *n || bin.contains(n) || app == *n || app.contains(n))
        {
            return Some(((*display).to_string(), (*rule_key).to_string()));
        }
    }
    None
}

fn match_conference_text(text: &str) -> Option<(String, String)> {
    let lower = text.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    for (needles, display, rule_key) in CONFERENCE_SITES {
        if needles.iter().any(|n| lower.contains(n)) {
            return Some(((*display).to_string(), (*rule_key).to_string()));
        }
    }
    None
}

/// Evaluate whether an active meeting is taking place from audio streams + focused window.
pub fn detect_meeting(
    audio: &AudioSnapshot,
    focused: Option<&FocusedContext>,
) -> Option<MeetingCandidate> {
    if audio.inputs.is_empty() {
        return None;
    }

    // Build output match sets by binary/app/pid so chat apps require active playback too.
    let output_pids: HashSet<u32> = audio.outputs.iter().filter_map(|s| s.pid).collect();
    let output_names: Vec<String> = audio
        .outputs
        .iter()
        .flat_map(|s| {
            [
                s.binary.to_ascii_lowercase(),
                s.app_name.to_ascii_lowercase(),
            ]
        })
        .filter(|s| !s.is_empty())
        .collect();

    let mut browser_holding_mic: Option<&AudioStreamInfo> = None;

    for stream in &audio.inputs {
        if let Some((display, rule_key)) = match_stream_table(stream, CALL_APPS) {
            return Some(MeetingCandidate {
                meeting: display.clone(),
                rule_key,
                app_id: preferred_app_id(stream),
                note_title: display,
            });
        }
        if let Some((display, rule_key)) = match_stream_table(stream, CHAT_APPS_WITH_CALLS) {
            let has_pid_out = stream.pid.is_some_and(|p| output_pids.contains(&p));
            let s_bin = stream.binary.to_ascii_lowercase();
            let s_app = stream.app_name.to_ascii_lowercase();
            let has_name_out = output_names
                .iter()
                .any(|o| (!s_bin.is_empty() && o == &s_bin) || (!s_app.is_empty() && o == &s_app));
            if has_pid_out || has_name_out {
                return Some(MeetingCandidate {
                    meeting: display.clone(),
                    rule_key,
                    app_id: preferred_app_id(stream),
                    note_title: display,
                });
            }
        }
        if is_browser_token(&stream.binary) || is_browser_token(&stream.app_name) {
            // Check stream's own media/app string first (Chromium often includes site or tab hints).
            if let Some((display, rule_key)) = match_conference_text(&stream.media_name)
                .or_else(|| match_conference_text(&stream.app_name))
            {
                return Some(MeetingCandidate {
                    meeting: display.clone(),
                    rule_key,
                    app_id: preferred_app_id(stream),
                    note_title: display,
                });
            }
            if browser_holding_mic.is_none() {
                browser_holding_mic = Some(stream);
            }
        }
    }

    // Browser holds mic: inspect focused window title for Meet/Zoom/Teams/Slack/Discord tabs.
    if let Some(browser) = browser_holding_mic {
        if let Some(ctx) = focused {
            if is_browser_token(&ctx.app) || ctx.app.is_empty() {
                if let Some((display, rule_key)) = match_conference_text(&ctx.title) {
                    return Some(MeetingCandidate {
                        meeting: display.clone(),
                        rule_key,
                        app_id: preferred_app_id(browser),
                        note_title: display,
                    });
                }
            }
        }
    }

    None
}

fn preferred_app_id(stream: &AudioStreamInfo) -> String {
    if !stream.binary.is_empty() {
        stream.binary.clone()
    } else {
        stream.app_name.clone()
    }
}

#[derive(Clone, Debug)]
struct CallRecord {
    app_id: String,
    last_seen: Instant,
    accepted: bool,
    held_off: bool,
}

/// Prompt pacing & per-call state machine matching `MeetingPromptPolicy` on macOS.
#[derive(Debug)]
pub struct MeetingPromptPolicy {
    declined: HashMap<String, Instant>,
    calls: HashMap<String, CallRecord>,
}

impl Default for MeetingPromptPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl MeetingPromptPolicy {
    pub fn new() -> Self {
        Self {
            declined: HashMap::new(),
            calls: HashMap::new(),
        }
    }

    pub fn call_key(candidate: &MeetingCandidate) -> String {
        if candidate.rule_key.contains('.') {
            candidate.rule_key.clone()
        } else {
            format!(
                "{}:{}",
                candidate.app_id.to_ascii_lowercase(),
                candidate.meeting
            )
        }
    }

    /// Evaluate the candidate against user mode, rules, decline cooldown, and call history.
    pub fn decide(
        &mut self,
        candidate: &MeetingCandidate,
        settings: &Settings,
        recording_active: bool,
        now: Instant,
    ) -> MeetingDecision {
        let mode = settings.meeting_mode();
        if mode == MeetingMode::Off {
            return MeetingDecision::Ignore;
        }

        let key = Self::call_key(candidate);
        let entry = self.calls.entry(key.clone()).or_insert_with(|| CallRecord {
            app_id: candidate.app_id.clone(),
            last_seen: now,
            accepted: false,
            held_off: false,
        });
        entry.last_seen = now;
        entry.app_id = candidate.app_id.clone();

        if recording_active {
            return MeetingDecision::Ignore;
        }

        // Prune expired calls that disappeared longer than `CALL_END_GAP`? Only inactive ones
        // (for currently active key `last_seen` was just updated above).
        let stale_keys: Vec<String> = self
            .calls
            .iter()
            .filter(|(k, rec)| *k != &key && now.duration_since(rec.last_seen) >= CALL_END_GAP)
            .map(|(k, _)| k.clone())
            .collect();
        for k in stale_keys {
            self.calls.remove(&k);
        }

        let base = match mode {
            MeetingMode::Off => return MeetingDecision::Ignore,
            MeetingMode::EveryCall => MeetingDecision::AskOnce(candidate.clone()),
            MeetingMode::Rules => match settings.meeting_rule_for(&candidate.rule_key) {
                Some(MeetingRule::Always) => MeetingDecision::RecordNow(candidate.clone()),
                Some(MeetingRule::Never) => return MeetingDecision::Ignore,
                None => MeetingDecision::AskRule(candidate.clone()),
            },
        };

        let rec = &self.calls[&key];
        if rec.held_off {
            return MeetingDecision::Ignore;
        }
        if rec.accepted {
            return MeetingDecision::RecordNow(candidate.clone());
        }

        if let Some(declined_at) = self.declined.get(&candidate.meeting) {
            if now.duration_since(*declined_at) < QUIET_AFTER_DECLINE {
                return MeetingDecision::Ignore;
            }
        }

        base
    }

    pub fn mark_accepted(&mut self, candidate: &MeetingCandidate, now: Instant) {
        let key = Self::call_key(candidate);
        let rec = self.calls.entry(key).or_insert_with(|| CallRecord {
            app_id: candidate.app_id.clone(),
            last_seen: now,
            accepted: true,
            held_off: false,
        });
        rec.last_seen = now;
        rec.accepted = true;
        rec.held_off = false;
    }

    pub fn hold_off(&mut self, candidate: &MeetingCandidate, now: Instant) {
        let key = Self::call_key(candidate);
        let rec = self.calls.entry(key).or_insert_with(|| CallRecord {
            app_id: candidate.app_id.clone(),
            last_seen: now,
            accepted: false,
            held_off: true,
        });
        rec.last_seen = now;
        rec.accepted = false;
        rec.held_off = true;
    }

    pub fn declined(&mut self, meeting_name: &str, now: Instant) {
        self.declined.insert(meeting_name.to_string(), now);
    }

    /// True if the currently recording call's app still holds mic/audio output or within gap.
    pub fn still_in_call(
        &mut self,
        candidate: &MeetingCandidate,
        audio: &AudioSnapshot,
        now: Instant,
    ) -> bool {
        let app = candidate.app_id.to_ascii_lowercase();
        let active_now = audio.inputs.iter().chain(audio.outputs.iter()).any(|s| {
            s.binary.eq_ignore_ascii_case(&app)
                || s.app_name.eq_ignore_ascii_case(&app)
                || (!app.is_empty()
                    && (s.binary.to_ascii_lowercase().contains(&app)
                        || s.app_name.to_ascii_lowercase().contains(&app)))
        });
        let key = Self::call_key(candidate);
        let rec = self.calls.entry(key).or_insert_with(|| CallRecord {
            app_id: candidate.app_id.clone(),
            last_seen: now,
            accepted: true,
            held_off: false,
        });
        if active_now {
            rec.last_seen = now;
            return true;
        }
        now.duration_since(rec.last_seen) < CALL_END_GAP
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{set_in, set_meeting_rule_in, Settings, MEETING_MODE};

    fn scratch(name: &str) -> std::path::PathBuf {
        let root =
            std::env::temp_dir().join(format!("phonon-detect-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn parses_pactl_streams_and_ignores_phonon_and_parecord() {
        let sample = r#"
Source Output #42
    Driver: PipeWire
    Owner Module: 4294967295
    Properties:
        application.name = "Phonon"
        application.process.id = "9999"
        application.process.binary = "phonon"
        media.name = "RecordStream"
Source Output #43
    Properties:
        application.name = "parecord"
        application.process.id = "1234"
        application.process.binary = "parecord"
Source Output #44
    Properties:
        application.name = "Google Chrome"
        application.process.id = "5511"
        application.process.binary = "chrome"
        media.name = "AudioCapture"
"#;
        let parsed = parse_pactl_streams(sample, 9999);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].binary, "chrome");
        assert_eq!(parsed[0].pid, Some(5511));
    }

    #[test]
    fn detects_google_meet_in_chrome_when_chrome_holds_mic() {
        let snap = AudioSnapshot {
            inputs: vec![AudioStreamInfo {
                pid: Some(5511),
                binary: "chrome".into(),
                app_name: "Google Chrome".into(),
                media_name: "WebRTC".into(),
            }],
            outputs: vec![],
        };
        let focused = FocusedContext {
            app: "google-chrome".into(),
            title: "Meet - abc-defg-hij - Google Chrome".into(),
            pid: Some(5511),
        };
        let cand = detect_meeting(&snap, Some(&focused)).expect("meet detected");
        assert_eq!(cand.meeting, "Google Meet");
        assert_eq!(cand.rule_key, "meet.google.com");
    }

    #[test]
    fn chat_app_requires_playback_stream_too() {
        let mic_only = AudioSnapshot {
            inputs: vec![AudioStreamInfo {
                pid: Some(200),
                binary: "Discord".into(),
                app_name: "WEBRTC VoiceEngine".into(),
                media_name: "rec".into(),
            }],
            outputs: vec![],
        };
        assert_eq!(detect_meeting(&mic_only, None), None);

        let full_call = AudioSnapshot {
            inputs: mic_only.inputs,
            outputs: vec![AudioStreamInfo {
                pid: Some(200),
                binary: "Discord".into(),
                app_name: "WEBRTC VoiceEngine".into(),
                media_name: "play".into(),
            }],
        };
        let cand = detect_meeting(&full_call, None).expect("discord call");
        assert_eq!(cand.meeting, "Discord");
        assert_eq!(cand.rule_key, "discord");
    }

    #[test]
    fn prompt_policy_respects_rules_declines_and_hold_off() {
        let root = scratch("policy");
        let mut policy = MeetingPromptPolicy::new();
        let now = Instant::now();
        let cand = MeetingCandidate {
            meeting: "Zoom".into(),
            rule_key: "zoom".into(),
            app_id: "zoom".into(),
            note_title: "Zoom".into(),
        };

        let s = Settings::load_in(&root);
        assert_eq!(
            policy.decide(&cand, &s, false, now),
            MeetingDecision::AskRule(cand.clone())
        );

        policy.declined("Zoom", now);
        assert_eq!(
            policy.decide(&cand, &s, false, now + Duration::from_secs(60)),
            MeetingDecision::Ignore
        );

        set_meeting_rule_in(&root, "zoom", Some(MeetingRule::Always)).unwrap();
        let s = Settings::load_in(&root);
        let later = now + QUIET_AFTER_DECLINE + Duration::from_secs(1);
        assert_eq!(
            policy.decide(&cand, &s, false, later),
            MeetingDecision::RecordNow(cand.clone())
        );

        policy.hold_off(&cand, later);
        assert_eq!(
            policy.decide(&cand, &s, false, later + Duration::from_secs(5)),
            MeetingDecision::Ignore
        );

        set_in(&root, MEETING_MODE, "every_call".into()).unwrap();
        let s = Settings::load_in(&root);
        let fresh_call = MeetingCandidate {
            meeting: "Google Meet".into(),
            rule_key: "meet.google.com".into(),
            app_id: "chrome".into(),
            note_title: "Google Meet".into(),
        };
        assert_eq!(
            policy.decide(&fresh_call, &s, false, later),
            MeetingDecision::AskOnce(fresh_call)
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
