//! The Linux desktop application: tray, dictation key, capture, correction, insertion.
//!
//! The same flow as Windows (`win/mod.rs`): first-run download, a startup check
//! on the embedded fixture, then hold the key to dictate, or tap it to start and tap again to stop.
//! Works on X11 and Wayland alike because the key and the paste go through the
//! kernel (evdev and uinput), not through the display server.

pub mod capture;
pub mod cue;
pub mod duck;
pub mod gnome_ext;
pub mod hook;
pub mod inject;
pub mod live;
pub mod meeting_audio;
pub mod meeting_detect;
pub mod meeting_popup;
pub mod overlay;
pub mod snap;
pub mod tray;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use phonon_hotkey::autostop::{self, Decision};
use phonon_hotkey::Action;

use crate::fetch;
use crate::history;
use crate::manifest;
use crate::meetings::{self, MeetingCommand, MeetingMeta, MeetingStatus};
use crate::paths;
use crate::pipeline::Engine;

/// A key action carries the number of the dictation the indicator lit for its press (`indicator::press`).
enum Event {
    Key(Action, u64),
    Menu(tray::Command),
    Wake,
}

/// Set once the startup check passes; the key thread drops presses until then (as on Windows), so a
/// press during the first-run download neither lights the tray nor replays minutes later.
static READY: AtomicBool = AtomicBool::new(false);

/// While recording, the worker reads the recorder's file this often: the indicator's voice level
/// and the latched auto-stop both follow it. 20 ms matches PipeWire's audio chunks smoothly.
const LEVEL_POLL: Duration = Duration::from_millis(20);
/// Between dictations (and for the tray's "recording 3.5 s"), the worker's slower beat.
const IDLE_POLL: Duration = Duration::from_millis(500);

/// The udev rule the .deb installs (linux/70-phonon.rules): the signed-in user may read keyboards and
/// write /dev/uinput, through logind's uaccess, so no group change and no logging out.
pub const UDEV_RULES: &str = include_str!("../../linux/70-phonon.rules");

/// The one-time root setup for a copy installed without the package.
pub fn setup_script() -> String {
    let rules: String = UDEV_RULES
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| format!("{l}\n"))
        .collect();
    format!(
        "sudo tee /etc/udev/rules.d/70-phonon.rules > /dev/null <<'RULES'\n{rules}RULES\n\
         echo uinput | sudo tee /etc/modules-load.d/phonon-uinput.conf > /dev/null\n\
         sudo modprobe uinput && sudo udevadm control --reload && sudo udevadm trigger"
    )
}

/// The command as the user installed it: `phonon` from the .deb, `phonon-win` from a bare download.
pub fn command_name() -> String {
    std::env::args()
        .next()
        .and_then(|a| {
            std::path::Path::new(&a)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "phonon".into())
}

/// What is missing for `run`, in words, or nothing.
pub fn missing_access() -> Vec<String> {
    let mut missing = Vec::new();
    let (readable, denied) = hook::devices();
    if readable.is_empty() {
        missing.push(format!(
            "cannot read any keyboard ({} found, permission denied)",
            denied.len()
        ));
    }
    if std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/uinput")
        .is_err()
    {
        missing.push("cannot write /dev/uinput (needed to paste)".into());
    }
    missing
}

pub fn setup() -> Result<()> {
    let missing = missing_access();
    if missing.is_empty() {
        println!(
            "Phonon has keyboard and paste access. Start it with `{} run`.",
            command_name()
        );
        return Ok(());
    }
    for m in &missing {
        println!("  missing: {m}");
    }
    println!(
        "\nRun this once (no need to log out), then start Phonon again:\n\n{}\n",
        setup_script()
    );
    Ok(())
}

/// Start the application. A fatal error is also shown as a notification: started from the desktop's
/// autostart, Phonon has no terminal, and an error only on stderr is invisible.
pub fn run() -> Result<()> {
    let result = app();
    if let Err(error) = &result {
        tray::notify("Phonon stopped", &format!("{error:#}"), true);
    }
    result
}

/// A dictation in progress: the recorder and, with a resident speech model, its stream.
struct Dictation {
    recording: capture::Recording,
    live: Option<live::Live>,
}

impl Dictation {
    fn seconds(&self) -> f64 {
        self.recording.seconds()
    }

    fn discard(self) {
        if let Some(l) = self.live {
            l.cancel();
        }
        self.recording.discard();
    }
}

struct ActiveMeeting {
    meta: MeetingMeta,
    dir: std::path::PathBuf,
    capture: meeting_audio::DualMeetingCapture,
    auto_candidate: Option<meeting_detect::MeetingCandidate>,
    entries: Arc<Mutex<Vec<meeting_audio::TranscriptEntry>>>,
    pending_spans: Arc<Mutex<Vec<meeting_audio::AudioSpan>>>,
    live_stop: Arc<AtomicBool>,
    live_worker: Option<std::thread::JoinHandle<()>>,
}

fn app() -> Result<()> {
    cue::prepare();
    duck::recover_after_crash();
    gnome_ext::ensure_installed();
    overlay::ensure_started();

    let (events, inbox) = channel::<Event>();
    let (menu_tx, menu_rx) = channel::<tray::Command>();
    tray::create(menu_tx);
    {
        let events = events.clone();
        meeting_popup::set_action_waker(move || {
            let _ = events.send(Event::Wake);
        });
    }
    refresh_history();
    {
        let events = events.clone();
        std::thread::spawn(move || {
            while let Ok(c) = menu_rx.recv() {
                if events.send(Event::Menu(c)).is_err() {
                    break;
                }
            }
        });
    }

    let missing = missing_access();
    if !missing.is_empty() {
        let text = format!(
            "{}. Run `{} setup` in a terminal for the one-time fix.",
            missing.join("; "),
            command_name()
        );
        anyhow::bail!("Phonon needs keyboard access: {text}");
    }
    inject::prepare()?;
    let (key_tx, key_rx) = channel::<Action>();
    let (name, code) = hook::configured_key();
    hook::install(code, key_tx)?;
    std::thread::spawn(move || {
        let mut last_hint: Option<Instant> = None;
        // the dictation the last press lit; its key-up releases that one and no other
        let mut held = 0;
        while let Ok(a) = key_rx.recv() {
            if !READY.load(Ordering::Acquire) {
                let due = last_hint.is_none_or(|t| t.elapsed() >= Duration::from_secs(15));
                if matches!(a, Action::Start) && due {
                    let doing = tray::status();
                    let body = if doing.is_empty() {
                        "Dictation starts as soon as the models are ready.".to_string()
                    } else {
                        format!("Dictation starts as soon as the models are ready (now: {doing}).")
                    };
                    tray::notify("Phonon is still setting up", &body, false);
                    last_hint = Some(Instant::now());
                }
                continue;
            }
            // The indicator moves on the key itself, on this thread, not after the worker has
            // started the recorder: the press must be felt within a frame.
            match a {
                Action::Start => held = crate::indicator::press(),
                Action::Stop => crate::indicator::release(held),
                Action::None => {}
            }
            if events.send(Event::Key(a, held)).is_err() {
                break;
            }
        }
    });

    let pending: Vec<_> = manifest::ALL
        .iter()
        .filter(|c| !fetch::installed(c))
        .collect();
    if !pending.is_empty() {
        let total: u64 = pending.iter().map(|c| c.download_bytes()).sum();
        tray::notify(
            "Phonon is setting up",
            &format!(
                "Downloading {} of speech and correction models. Phonon works offline afterwards.",
                manifest::human_bytes(total)
            ),
            false,
        );
    }
    fetch::ensure_all(&mut |p| tray::set_status(&p.line()))
        .context("download the speech and correction models")?;
    tray::set_status("loading the correction model");
    let mut engine = Engine::start(crate::backends::DEFAULT_MANIFEST)?;
    tray::set_status("running the startup check");
    let wav = paths::data_root().join("startup.wav");
    std::fs::write(&wav, crate::STARTUP_WAV).context("write the startup fixture")?;
    let check = crate::startup_check_with_fallback(&mut engine, &wav, false)?;
    eprintln!("phonon: startup check passed: {}", check.polished);
    crate::settings::record_engine(&engine.route());
    let engine = Arc::new(engine);

    let mut idle = format!("ready. Hold {name} to dictate");
    tray::set_status(&idle);
    READY.store(true, Ordering::Release);
    snap::start();
    tray::notify(
        "Phonon is ready",
        // one line in a GNOME notification (about 45 characters): the longer
        // "or tap it to start and tap again to stop" was cut off mid-word
        &format!("Hold {name} to dictate, or tap to toggle."),
        false,
    );
    crate::update::start(|found| {
        tray::notify(
            &format!("Phonon {} is out", found.title),
            "Download it from the tray menu.",
            false,
        );
        tray::refresh();
    });

    let mut recording: Option<Dictation> = None;
    let mut active_meeting: Option<ActiveMeeting> = None;
    let meeting_busy = Arc::new(AtomicBool::new(false));
    let dictating_now = Arc::new(AtomicBool::new(false));
    let mut detect_policy = meeting_detect::MeetingPromptPolicy::new();
    let mut live_enabled = crate::settings::Settings::load().live_text();
    let mut last_meeting_poll = Instant::now();
    let mut last_detect_poll = Instant::now() - Duration::from_secs(3);
    let mut last_span_poll = Instant::now();
    let mut last_prompted_call: Option<String> = None;
    meetings::write_status_in(&paths::data_root(), &MeetingStatus::default());

    // The indicator's number for the dictation `recording` belongs to: every indicator call for it
    // names it, so a dictation that finishes after the next key press leaves that one's light alone.
    let mut lit: u64 = 0;
    let mut settings_watch = crate::settings::Watch::of(crate::settings::FILE);
    let _ = settings_watch.changed_in(&paths::data_root());
    // the settings window can clear the history; the tray's recent list follows
    let mut history_watch = crate::settings::Watch::of(history::LOG_FILE);
    let _ = history_watch.changed_in(&paths::data_root());
    // The last key, menu or recording activity: a long dictation's recogniser memory is given
    // back only after `asr::SHRINK_AFTER_IDLE` without any (`Engine::shrink_speech_model`).
    let mut last_active = Instant::now();
    // the last slow beat: status text, settings and history watches
    let mut last_beat = Instant::now();
    loop {
        let wait = if recording.is_some() {
            LEVEL_POLL
        } else {
            IDLE_POLL
        };
        let event = match inbox.recv_timeout(wait) {
            Ok(e) => {
                last_active = Instant::now();
                e
            }
            Err(RecvTimeoutError::Timeout) => {
                let beat = recording.is_none() || last_beat.elapsed() >= IDLE_POLL;
                if beat {
                    last_beat = Instant::now();
                }
                if recording.is_none()
                    && active_meeting.is_none()
                    && !meeting_busy.load(Ordering::Relaxed)
                    && last_active.elapsed() >= crate::asr::SHRINK_AFTER_IDLE
                {
                    engine.shrink_speech_model();
                }
                // The settings window writes settings.json; a new key applies here,
                // between dictations. Mode, history and the clipboard rule are read
                // at each dictation.
                if recording.is_none() && beat {
                    let root = paths::data_root();
                    let settings_changed = settings_watch.changed_in(&root);
                    if settings_changed {
                        if let Some(label) = hook::follow_settings() {
                            idle = format!("ready. Hold {label} to dictate");
                            tray::set_status(&idle);
                        }
                        cue::follow_settings();
                        duck::follow_settings();
                        overlay::follow_settings();
                        live_enabled = crate::settings::Settings::load().live_text();
                    }
                    if history_watch.changed_in(&root) || settings_changed {
                        refresh_history();
                    }
                }
                if recording.is_none() && last_meeting_poll.elapsed() >= IDLE_POLL {
                    last_meeting_poll = Instant::now();
                    if let Some(cmd) = meetings::take_command_in(&paths::data_root()) {
                        handle_meeting_cmd(
                            cmd,
                            &engine,
                            &mut active_meeting,
                            &meeting_busy,
                            &dictating_now,
                            &mut detect_policy,
                        );
                    }
                }
                drain_meeting_ui_actions(
                    &engine,
                    &mut active_meeting,
                    &meeting_busy,
                    &dictating_now,
                    &mut detect_policy,
                    &mut last_prompted_call,
                );
                if recording.is_none() && last_detect_poll.elapsed() >= Duration::from_secs(3) {
                    last_detect_poll = Instant::now();
                    let snap = meeting_detect::live_audio_snapshot();
                    let now_i = Instant::now();
                    let stopped_auto = active_meeting
                        .as_ref()
                        .and_then(|m| m.auto_candidate.as_ref())
                        .is_some_and(|cand| !detect_policy.still_in_call(cand, &snap, now_i));
                    if stopped_auto {
                        if let Some(done) = active_meeting.take() {
                            stop_meeting(done, &engine, &meeting_busy, false);
                        }
                    } else if active_meeting.is_none() {
                        let focused = meeting_detect::live_focused_context();
                        if let Some(cand) = meeting_detect::detect_meeting(&snap, focused.as_ref())
                        {
                            let settings = crate::settings::Settings::load();
                            let decision = detect_policy.decide(&cand, &settings, false, now_i);
                            match decision {
                                meeting_detect::MeetingDecision::RecordNow(c) => {
                                    detect_policy.mark_accepted(&c, now_i);
                                    start_meeting_recording(
                                        &engine,
                                        &mut active_meeting,
                                        &dictating_now,
                                        Some(c.note_title.clone()),
                                        Some(c),
                                    );
                                    last_prompted_call = None;
                                }
                                meeting_detect::MeetingDecision::AskOnce(c) => {
                                    let ck = meeting_detect::MeetingPromptPolicy::call_key(&c);
                                    if last_prompted_call.as_deref() != Some(ck.as_str()) {
                                        last_prompted_call = Some(ck);
                                        overlay::show_meeting_popup(
                                            meeting_popup::MeetingPopupKind::AskOnce {
                                                candidate: c,
                                            },
                                            meeting_popup::QUESTION_TTL,
                                        );
                                    }
                                }
                                meeting_detect::MeetingDecision::AskRule(c) => {
                                    let ck = meeting_detect::MeetingPromptPolicy::call_key(&c);
                                    if last_prompted_call.as_deref() != Some(ck.as_str()) {
                                        last_prompted_call = Some(ck);
                                        overlay::show_meeting_popup(
                                            meeting_popup::MeetingPopupKind::AskRule {
                                                candidate: c,
                                            },
                                            meeting_popup::QUESTION_TTL,
                                        );
                                    }
                                }
                                meeting_detect::MeetingDecision::Ignore => {}
                            }
                        } else {
                            last_prompted_call = None;
                        }
                    }
                }
                if recording.is_none() && last_span_poll.elapsed() >= Duration::from_secs(2) {
                    if let Some(m) = active_meeting.as_mut() {
                        last_span_poll = Instant::now();
                        let ready = m.capture.take_ready_spans(false);
                        if !ready.is_empty() {
                            if let Ok(mut q) = m.pending_spans.lock() {
                                q.extend(ready);
                            }
                        }
                    }
                }
                if let Some(d) = &mut recording {
                    last_active = Instant::now();
                    // every LEVEL_POLL: also feeds the indicator's voice level (capture.rs)
                    let decision = d.recording.auto_stop(hook::latched());
                    // and the stream, which starts a round when one is due (live.rs)
                    let fresh = d.recording.take_new();
                    if let Some(l) = &d.live {
                        l.feed(&fresh);
                    }
                    match decision {
                        Decision::KeepRecording => {
                            if beat {
                                tray::set_status(&format!("recording {:.1} s", d.seconds()))
                            }
                        }
                        // The key is up (it latched), so the next press must start, not
                        // stop; then the same stop the next tap would make.
                        Decision::Commit => {
                            eprintln!(
                                "phonon: latched dictation silent for {} s after speech; stopping",
                                autostop::SILENCE_AFTER_SPEECH_SECONDS
                            );
                            hook::reset_latch();
                            dictating_now.store(false, Ordering::Release);
                            finish(&engine, recording.take(), lit, &idle);
                        }
                        Decision::Discard => {
                            eprintln!(
                                "phonon: latched dictation heard no speech in {} s; discarding",
                                autostop::NO_SPEECH_SECONDS
                            );
                            hook::reset_latch();
                            dictating_now.store(false, Ordering::Release);
                            duck::set_active(false);
                            if let Some(r) = recording.take() {
                                r.discard();
                            }
                            overlay::clear_live_text();
                            crate::indicator::dropped(lit);
                            tray::set_status(&idle);
                        }
                    }
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        match event {
            Event::Wake => {
                drain_meeting_ui_actions(
                    &engine,
                    &mut active_meeting,
                    &meeting_busy,
                    &dictating_now,
                    &mut detect_policy,
                    &mut last_prompted_call,
                );
            }
            Event::Menu(tray::Command::Quit) => {
                if let Some(m) = active_meeting.take() {
                    stop_meeting(m, &engine, &meeting_busy, false);
                }
                duck::restore_now();
                snap::stop();
                tray::set_last(None);
                break;
            }
            Event::Menu(tray::Command::OpenFolder) => {
                let _ = std::process::Command::new("xdg-open")
                    .arg(paths::data_root())
                    .spawn();
            }
            Event::Menu(tray::Command::Toggle) => {
                hook::reset_latch();
                if recording.is_some() {
                    dictating_now.store(false, Ordering::Release);
                    finish(&engine, recording.take(), lit, &idle);
                } else {
                    lit = crate::indicator::press();
                    overlay::clear_live_text();
                    recording = begin(&engine, lit, live_enabled);
                    dictating_now.store(recording.is_some(), Ordering::Release);
                }
            }
            Event::Menu(tray::Command::ToggleMeeting) => {
                let cmd = if active_meeting.is_some() {
                    MeetingCommand::Stop
                } else {
                    MeetingCommand::Start
                };
                handle_meeting_cmd(
                    cmd,
                    &engine,
                    &mut active_meeting,
                    &meeting_busy,
                    &dictating_now,
                    &mut detect_policy,
                );
            }
            // The key thread lit this dictation at the press; the worker never lights it again, so
            // a Start that waited here behind a slow dictation, its key long up, stays processing.
            Event::Key(Action::Start, dictation) => {
                // a press during a recording (a menu start, then the key) takes its light over
                lit = dictation;
                if recording.is_none() {
                    overlay::clear_live_text();
                    recording = begin(&engine, lit, live_enabled);
                    dictating_now.store(recording.is_some(), Ordering::Release);
                }
            }
            Event::Key(Action::Stop, dictation) => {
                // with no recording (the microphone failed to open), the key's own dictation
                let dictation = if recording.is_some() { lit } else { dictation };
                dictating_now.store(false, Ordering::Release);
                finish(&engine, recording.take(), dictation, &idle)
            }
            Event::Key(Action::None, _) => {}
            Event::Menu(tray::Command::ToggleHistory) => toggle_history(),
            // The recorder is still writing the active recording's file; leave it.
            Event::Menu(tray::Command::ClearHistory) => {
                clear_history(recording.as_ref().map(|d| d.recording.path()))
            }
            Event::Menu(tray::Command::CopyRecent(text)) => copy_recent(text),
        }
    }
    Ok(())
}

/// Whether the desktop session is locked (logind's LockedHint, which GNOME, KDE and other lockers set).
/// The key reader sees keys on the lock screen too: on 2026-11-06 a VM's screen locked during a test and
/// Phonon typed eight dictations into the password field. While locked, Phonon neither records nor pastes.
/// Unknown (no logind) counts as unlocked.
fn session_locked() -> bool {
    // the user's graphical session first: a Phonon started from a terminal or ssh inherits that session's id
    let uid = unsafe { libc::getuid() }.to_string();
    let display = std::process::Command::new("loginctl")
        .args(["show-user", &uid, "-p", "Display", "--value"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    let session = display.or_else(|| std::env::var("XDG_SESSION_ID").ok());
    let Some(session) = session.filter(|s| !s.is_empty()) else {
        return false;
    };
    std::process::Command::new("loginctl")
        .args(["show-session", &session, "-p", "LockedHint", "--value"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim() == "yes")
        .unwrap_or(false)
}

/// Start the recorder for dictation `lit` (the indicator's number), and its stream when the speech
/// model is resident; or fade its light.
fn begin(engine: &Arc<Engine>, lit: u64, live_text: bool) -> Option<Dictation> {
    let recording = start_recorder(lit)?;
    Some(Dictation {
        recording,
        live: live::Live::start(engine, live_text),
    })
}

fn start_recorder(lit: u64) -> Option<capture::Recording> {
    if session_locked() {
        eprintln!("phonon: screen is locked; not recording");
        crate::indicator::dropped(lit);
        return None;
    }
    duck::set_active(true);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    match capture::start(&paths::recordings().join(format!("{stamp}.wav"))) {
        Ok(r) => {
            snap::set_recording(true);
            let _ = snap::resolve_for_dictation_start();
            tray::set_status(&format!("recording from {}", r.device()));
            Some(r)
        }
        Err(error) => {
            duck::set_active(false);
            crate::indicator::dropped(lit);
            tray::notify("Phonon cannot hear you", &format!("{error:#}"), true);
            None
        }
    }
}

/// End dictation `lit` (the indicator's number for it): transcribe, correct, insert.
fn finish(engine: &Engine, dictation: Option<Dictation>, lit: u64, idle: &str) {
    // Whatever way this returns, a panic included, the light does not stay on (a no-op once the
    // dictation was pasted or dropped, or once a newer dictation owns the indicator).
    let light = crate::indicator::Lit(lit);
    let Some(Dictation { recording, live }) = dictation else {
        duck::set_active(false);
        return;
    };
    // Processing starts at key-up. The key thread already released this dictation; a menu stop, an
    // auto-stop, or a key stopping a menu-started dictation did not come through it. Only this
    // dictation's listening can end here, never a newer one's.
    crate::indicator::release(lit);
    duck::set_active(false);
    snap::set_recording(false);
    let key_up = std::time::Instant::now();
    // Asked now, beside the recognition: the lock check runs loginctl twice and the writing mode
    // asks the desktop for the focused app (tens of ms that were on the way to the paste).
    let locked = std::thread::spawn(session_locked);
    let mode = std::thread::spawn(|| crate::mode::current().to_string());
    let seconds = recording.seconds();
    // The recorder writes this file as it records, so a long dictation survives
    // a crash; with local history off it is deleted once the text is in.
    let wav = recording.path().to_path_buf();
    tray::set_status("transcribing");
    let outcome = match live {
        // streamed: stop the recorder, transcribe only what the rounds may still revise, correct
        // (or take the correction made while speaking); a failure goes through the file as before
        Some(live) => {
            let stopping = Instant::now();
            let streamed = recording.finish_with_tail().and_then(|(_, tail)| {
                let stop_ms = stopping.elapsed().as_millis();
                let mode = mode
                    .join()
                    .unwrap_or_else(|_| crate::polish::DEFAULT_MODE.into());
                let released = live.release(&tail, &mode)?;
                eprintln!(
                    "phonon: streamed: {} rounds, release {}, recorder stop {stop_ms} ms, \
                     waited {:.0} ms for a round, correction {}",
                    released.rounds,
                    released.release,
                    released.round_wait_ms,
                    if released.refined_early {
                        "made while speaking"
                    } else {
                        "at key-up"
                    }
                );
                Ok(released.result)
            });
            match streamed {
                Ok(result) => Ok(result),
                Err(error) => {
                    eprintln!("phonon: streaming failed, transcribing the file: {error:#}");
                    engine.dictate(&wav)
                }
            }
        }
        None => {
            drop(mode);
            recording.finish().and_then(|wav| engine.dictate(&wav))
        }
    };
    let locked = locked.join().unwrap_or(false);
    match &outcome {
        Ok(result) => {
            eprintln!(
                "phonon: {}; text ready {} ms after key-up",
                result.summary(),
                key_up.elapsed().as_millis()
            );
            if result.polished.trim().is_empty() {
                snap::cancel_pass();
                overlay::clear_live_text();
                crate::indicator::dropped(lit);
                tray::set_status("nothing was said");
            } else {
                // Before the paste, so the tray has it whatever happens next,
                // including a screen that locked while recording.
                let polished = result.polished.trim().to_string();
                tray::set_last(Some(polished.clone()));
                if locked {
                    snap::cancel_pass();
                    overlay::clear_live_text();
                    eprintln!("phonon: screen locked while recording; text not inserted");
                    crate::indicator::dropped(lit);
                } else {
                    overlay::finish_live_text(Some(&polished));
                    let _snapped = snap::prepare_for_paste();
                    let text = format!("{polished} ");
                    let after = crate::settings::Settings::load().clipboard_after_paste();
                    match inject::insert(&text, after) {
                        Ok(path) => {
                            snap::did_finish_paste(true);
                            crate::indicator::dropped(lit);
                            eprintln!(
                                "phonon: {path} {} chars, key-up to insert {} ms",
                                text.len(),
                                key_up.elapsed().as_millis()
                            )
                        }
                        Err(error) => {
                            snap::did_finish_paste(false);
                            // the error names the step that failed, never the text
                            eprintln!("phonon: could not insert the text: {error:#}");
                            keep_unpasted(&polished, lit);
                        }
                    }
                }
            }
        }
        Err(error) => {
            snap::cancel_pass();
            overlay::clear_live_text();
            crate::indicator::dropped(lit);
            tray::notify(
                "Phonon could not transcribe that",
                &format!("{error:#}"),
                true,
            )
        }
    }
    // Whatever path got here, never leave the core lit (a no-op once pasted or dropped).
    drop(light);
    if history::enabled() {
        let (raw, final_text) = match &outcome {
            Ok(result) => (result.raw.as_str(), result.polished.trim()),
            Err(_) => ("", ""),
        };
        let entry = history::Entry::new(history::now_ms(), seconds, raw, final_text, &wav);
        if let Err(error) = history::append(&entry) {
            eprintln!("phonon: could not save the dictation to history: {error:#}");
        }
        refresh_history();
    } else if !history::keep_wav(false, outcome.is_ok(), seconds) {
        history::remove_if_present(&wav);
    }
    tray::set_status(idle);
}

/// Show the history switch and the recent list as they are on disk.
fn refresh_history() {
    tray::set_history(history::enabled(), history::recent_now());
}

fn toggle_history() {
    let on = !history::enabled();
    match history::set_enabled_in(&paths::data_root(), on) {
        Ok(()) => {
            eprintln!("phonon: local history {}", if on { "on" } else { "off" });
            refresh_history();
        }
        Err(error) => tray::notify(
            "Phonon could not change Keep history",
            &format!("{error:#}"),
            true,
        ),
    }
}

/// No confirmation dialog: a tray menu has nowhere to put one, and the item
/// says what it does. `active` is a recording in progress, which stays.
fn clear_history(active: Option<&std::path::Path>) {
    match history::clear(active) {
        Ok(removed) => {
            eprintln!("phonon: history cleared ({removed} recordings removed)");
            refresh_history();
            tray::notify(
                "History cleared",
                &format!(
                    "Removed the dictation history and {removed} recording{}.",
                    if removed == 1 { "" } else { "s" }
                ),
                false,
            );
        }
        Err(error) => tray::notify(
            "Phonon could not clear history",
            &format!("{error:#}"),
            true,
        ),
    }
}

/// A dictation that could not be pasted stays on the clipboard and in the
/// tray's "Copy last dictation", and the notification says where it is.
fn keep_unpasted(text: &str, lit: u64) {
    crate::indicator::dropped(lit);
    match inject::copy(text) {
        Ok(()) => tray::notify_private(
            crate::pipeline::NOT_PASTED_TITLE,
            crate::pipeline::NOT_PASTED_BODY,
            false,
        ),
        Err(error) => tray::notify(
            "Phonon could not insert the text",
            &format!("{error:#}. It is in the tray: Copy last dictation."),
            true,
        ),
    }
}

fn transcribe_meeting_span(
    engine: &Engine,
    span: &meeting_audio::AudioSpan,
) -> Option<meeting_audio::TranscriptEntry> {
    if !engine.resident() {
        engine.prepare(None);
    }
    let rec = engine.recognizer_handle();
    let res = rec.transcribe_samples(meeting_audio::SAMPLE_RATE as u32, &span.samples)?;
    let text = match res {
        Ok(t) => t.text.trim().to_string(),
        Err(e) => {
            eprintln!("phonon meeting span asr: {e:#}");
            return None;
        }
    };
    if text.is_empty() {
        return None;
    }
    Some(meeting_audio::TranscriptEntry {
        offset_ms: span.start_ms(),
        track: span.track,
        text,
    })
}

fn write_meeting_transcript(
    dir: &std::path::Path,
    root: &std::path::Path,
    entries: &[meeting_audio::TranscriptEntry],
) {
    let text = meeting_audio::format_transcript(entries);
    if text.is_empty() {
        return;
    }
    let body = format!("{text}\n");
    let _ = std::fs::write(dir.join("transcript.txt"), &body);
    let _ = std::fs::write(meetings::dir_in(root).join("latest.txt"), &body);
}

fn start_meeting_recording(
    engine: &Arc<Engine>,
    active_meeting: &mut Option<ActiveMeeting>,
    dictating_now: &Arc<AtomicBool>,
    title: Option<String>,
    auto_candidate: Option<meeting_detect::MeetingCandidate>,
) {
    if active_meeting.is_some() {
        return;
    }
    let root = paths::data_root();
    let now = history::now_ms();
    let title = title.unwrap_or_else(|| "Meeting Note".to_string());
    let meta = match meetings::create_folder_in(&root, now, &title) {
        Ok(m) => m,
        Err(e) => {
            meetings::write_status_in(
                &root,
                &MeetingStatus {
                    last_error: Some(format!("{e:#}")),
                    ..Default::default()
                },
            );
            return;
        }
    };
    let dir = meetings::dir_in(&root).join(&meta.id);
    match meeting_audio::DualMeetingCapture::start(&dir) {
        Ok(capture) => {
            overlay::set_meeting_recording(true);
            tray::set_meeting_recording(true);
            meetings::write_status_in(
                &root,
                &MeetingStatus {
                    recording: true,
                    active_id: Some(meta.id.clone()),
                    started_unix_ms: now,
                    busy: None,
                    last_error: None,
                },
            );

            let pending_spans = Arc::new(Mutex::new(Vec::<meeting_audio::AudioSpan>::new()));
            let entries = Arc::new(Mutex::new(Vec::<meeting_audio::TranscriptEntry>::new()));
            let live_stop = Arc::new(AtomicBool::new(false));

            let worker_engine = Arc::clone(engine);
            let worker_dict = Arc::clone(dictating_now);
            let worker_pending = Arc::clone(&pending_spans);
            let worker_entries = Arc::clone(&entries);
            let worker_stop = Arc::clone(&live_stop);
            let worker_dir = dir.clone();
            let worker_root = root.clone();
            let live_worker = std::thread::spawn(move || {
                while !worker_stop.load(Ordering::Acquire) {
                    if worker_dict.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(80));
                        continue;
                    }
                    let next_span = worker_pending
                        .lock()
                        .ok()
                        .and_then(|mut q| (!q.is_empty()).then(|| q.remove(0)));
                    if let Some(span) = next_span {
                        if let Some(entry) = transcribe_meeting_span(&worker_engine, &span) {
                            if let Ok(mut list) = worker_entries.lock() {
                                list.push(entry);
                                write_meeting_transcript(&worker_dir, &worker_root, &list);
                            }
                        }
                    } else {
                        std::thread::sleep(Duration::from_millis(120));
                    }
                }
            });

            *active_meeting = Some(ActiveMeeting {
                meta,
                dir,
                capture,
                auto_candidate,
                entries,
                pending_spans,
                live_stop,
                live_worker: Some(live_worker),
            });
            eprintln!("phonon: started dual-stream meeting recording");
        }
        Err(e) => {
            let _ = meetings::delete_in(&root, &meta.id);
            meetings::write_status_in(
                &root,
                &MeetingStatus {
                    last_error: Some(format!("Mic/system capture error: {e:#}")),
                    ..Default::default()
                },
            );
        }
    }
}

fn stop_meeting(
    mut active: ActiveMeeting,
    engine: &Arc<Engine>,
    meeting_busy: &Arc<AtomicBool>,
    by_user: bool,
) {
    let root = paths::data_root();
    overlay::set_meeting_recording(false);
    tray::set_meeting_recording(false);
    if by_user {
        overlay::show_meeting_popup(
            meeting_popup::MeetingPopupKind::Saved,
            meeting_popup::SAVED_TTL,
        );
    } else {
        overlay::hide_meeting_popup();
    }

    let engine = Arc::clone(engine);
    let busy = Arc::clone(meeting_busy);
    busy.store(true, Ordering::Release);
    meetings::write_status_in(
        &root,
        &MeetingStatus {
            recording: false,
            active_id: Some(active.meta.id.clone()),
            started_unix_ms: active.meta.created_unix_ms,
            busy: Some("Finalizing transcript".into()),
            last_error: None,
        },
    );

    std::thread::spawn(move || {
        active.live_stop.store(true, Ordering::Release);
        if let Some(h) = active.live_worker.take() {
            let _ = h.join();
        }
        let leftover: Vec<meeting_audio::AudioSpan> = active
            .pending_spans
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default();

        let (final_spans, secs) = match active.capture.stop_and_mix() {
            Ok((spans, mixed_wav)) => {
                let pcm_len = meeting_audio::read_wav_pcm_slice(&mixed_wav, 0, None).len();
                let secs = pcm_len as f64 / meeting_audio::SAMPLE_RATE as f64;
                (spans, secs)
            }
            Err(e) => {
                active.meta.status = format!("Error: {e:#}");
                let _ = meetings::save_meta(&active.dir, &active.meta);
                busy.store(false, Ordering::Release);
                meetings::write_status_in(
                    &root,
                    &MeetingStatus {
                        last_error: Some(format!("{e:#}")),
                        ..Default::default()
                    },
                );
                return;
            }
        };

        let mut all_entries = active.entries.lock().map(|g| g.clone()).unwrap_or_default();
        for span in leftover.into_iter().chain(final_spans) {
            if let Some(entry) = transcribe_meeting_span(&engine, &span) {
                all_entries.push(entry);
            }
        }
        write_meeting_transcript(&active.dir, &root, &all_entries);
        let full_transcript = meeting_audio::format_transcript(&all_entries);

        active.meta.duration_s = (secs * 100.0).round() / 100.0;
        active.meta.status = if full_transcript.trim().is_empty() {
            "Recorded".into()
        } else {
            "Transcribed".into()
        };
        if !full_transcript.trim().is_empty() {
            if let Ok(summary) = engine.summarize_meeting(&full_transcript) {
                if !summary.trim().is_empty() {
                    let _ = std::fs::write(
                        active.dir.join("summary.md"),
                        format!("{}\n", summary.trim()),
                    );
                    active.meta.status = "Summarized".into();
                }
            }
        }
        let _ = meetings::save_meta(&active.dir, &active.meta);
        eprintln!(
            "phonon: meeting finished ({:.1} s, {})",
            secs, active.meta.status
        );
        busy.store(false, Ordering::Release);
        meetings::write_status_in(&root, &MeetingStatus::default());
    });
}

fn drain_meeting_ui_actions(
    engine: &Arc<Engine>,
    active_meeting: &mut Option<ActiveMeeting>,
    meeting_busy: &Arc<AtomicBool>,
    dictating_now: &Arc<AtomicBool>,
    detect_policy: &mut meeting_detect::MeetingPromptPolicy,
    last_prompted_call: &mut Option<String>,
) {
    let now = Instant::now();
    for action in meeting_popup::drain_actions() {
        match action {
            meeting_popup::MeetingUiAction::StartManual => {
                overlay::hide_meeting_popup();
                start_meeting_recording(engine, active_meeting, dictating_now, None, None);
            }
            meeting_popup::MeetingUiAction::StopManual => {
                if let Some(m) = active_meeting.take() {
                    if let Some(cand) = m.auto_candidate.as_ref() {
                        detect_policy.hold_off(cand, now);
                    }
                    stop_meeting(m, engine, meeting_busy, true);
                }
            }
            meeting_popup::MeetingUiAction::AskOnceRecord(c) => {
                detect_policy.mark_accepted(&c, now);
                *last_prompted_call = None;
                start_meeting_recording(
                    engine,
                    active_meeting,
                    dictating_now,
                    Some(c.note_title.clone()),
                    Some(c),
                );
            }
            meeting_popup::MeetingUiAction::AskOnceNotNow(c) => {
                detect_policy.declined(&c.meeting, now);
                *last_prompted_call = None;
            }
            meeting_popup::MeetingUiAction::AskRuleAlways(c) => {
                let _ = crate::settings::set_meeting_rule(
                    &c.rule_key,
                    Some(crate::settings::MeetingRule::Always),
                );
                detect_policy.mark_accepted(&c, now);
                *last_prompted_call = None;
                start_meeting_recording(
                    engine,
                    active_meeting,
                    dictating_now,
                    Some(c.note_title.clone()),
                    Some(c.clone()),
                );
                overlay::show_meeting_popup(
                    meeting_popup::MeetingPopupKind::Undo {
                        text: format!("Will always record {} calls", c.meeting),
                        rule_key: c.rule_key,
                    },
                    meeting_popup::UNDO_TTL,
                );
            }
            meeting_popup::MeetingUiAction::AskRuleOnce(c) => {
                detect_policy.mark_accepted(&c, now);
                *last_prompted_call = None;
                start_meeting_recording(
                    engine,
                    active_meeting,
                    dictating_now,
                    Some(c.note_title.clone()),
                    Some(c),
                );
            }
            meeting_popup::MeetingUiAction::AskRuleNotNow(c) => {
                detect_policy.declined(&c.meeting, now);
                *last_prompted_call = None;
            }
            meeting_popup::MeetingUiAction::AskRuleNever(c) => {
                let _ = crate::settings::set_meeting_rule(
                    &c.rule_key,
                    Some(crate::settings::MeetingRule::Never),
                );
                *last_prompted_call = None;
                overlay::show_meeting_popup(
                    meeting_popup::MeetingPopupKind::Undo {
                        text: format!("Won't offer on {} calls", c.meeting),
                        rule_key: c.rule_key,
                    },
                    meeting_popup::UNDO_TTL,
                );
            }
            meeting_popup::MeetingUiAction::UndoRule(rule_key) => {
                let _ = crate::settings::set_meeting_rule(&rule_key, None);
                let matching = active_meeting
                    .as_ref()
                    .and_then(|m| m.auto_candidate.as_ref())
                    .is_some_and(|c| c.rule_key == rule_key);
                if matching {
                    if let Some(done) = active_meeting.take() {
                        if let Some(c) = done.auto_candidate.as_ref() {
                            detect_policy.hold_off(c, now);
                        }
                        stop_meeting(done, engine, meeting_busy, false);
                    }
                }
            }
        }
    }
}

fn handle_meeting_cmd(
    cmd: MeetingCommand,
    engine: &Arc<Engine>,
    active_meeting: &mut Option<ActiveMeeting>,
    meeting_busy: &Arc<AtomicBool>,
    dictating_now: &Arc<AtomicBool>,
    detect_policy: &mut meeting_detect::MeetingPromptPolicy,
) {
    let root = paths::data_root();
    match cmd {
        MeetingCommand::Start => {
            start_meeting_recording(engine, active_meeting, dictating_now, None, None);
        }
        MeetingCommand::Stop => {
            if let Some(m) = active_meeting.take() {
                if let Some(cand) = m.auto_candidate.as_ref() {
                    detect_policy.hold_off(cand, Instant::now());
                }
                stop_meeting(m, engine, meeting_busy, true);
            }
        }
        MeetingCommand::Transcribe { id } => {
            if meeting_busy.swap(true, Ordering::AcqRel) {
                return;
            }
            let engine = Arc::clone(engine);
            let busy = Arc::clone(meeting_busy);
            meetings::write_status_in(
                &root,
                &MeetingStatus {
                    busy: Some(format!("Transcribing {id}")),
                    ..Default::default()
                },
            );
            std::thread::spawn(move || {
                let dir = meetings::dir_in(&root).join(&id);
                let wav = dir.join("audio.wav");
                let err = match engine.transcribe_file(&wav) {
                    Ok(text) => {
                        let _ = std::fs::write(
                            dir.join("transcript.txt"),
                            format!("{}\n", text.trim()),
                        );
                        if let Ok(raw_m) = std::fs::read_to_string(dir.join("meta.json")) {
                            if let Ok(mut meta) = serde_json::from_str::<MeetingMeta>(&raw_m) {
                                meta.status = "Transcribed".into();
                                let _ = meetings::save_meta(&dir, &meta);
                            }
                        }
                        None
                    }
                    Err(e) => Some(format!("{e:#}")),
                };
                busy.store(false, Ordering::Release);
                meetings::write_status_in(
                    &root,
                    &MeetingStatus {
                        last_error: err,
                        ..Default::default()
                    },
                );
            });
        }
        MeetingCommand::Summarize { id } => {
            if meeting_busy.swap(true, Ordering::AcqRel) {
                return;
            }
            let engine = Arc::clone(engine);
            let busy = Arc::clone(meeting_busy);
            meetings::write_status_in(
                &root,
                &MeetingStatus {
                    busy: Some(format!("Summarizing {id}")),
                    ..Default::default()
                },
            );
            std::thread::spawn(move || {
                let dir = meetings::dir_in(&root).join(&id);
                let err = match std::fs::read_to_string(dir.join("transcript.txt")) {
                    Ok(transcript) => match engine.summarize_meeting(&transcript) {
                        Ok(summary) => {
                            let _ = std::fs::write(
                                dir.join("summary.md"),
                                format!("{}\n", summary.trim()),
                            );
                            if let Ok(raw_m) = std::fs::read_to_string(dir.join("meta.json")) {
                                if let Ok(mut meta) = serde_json::from_str::<MeetingMeta>(&raw_m) {
                                    meta.status = "Summarized".into();
                                    let _ = meetings::save_meta(&dir, &meta);
                                }
                            }
                            None
                        }
                        Err(e) => Some(format!("{e:#}")),
                    },
                    Err(e) => Some(format!("Read transcript: {e}")),
                };
                busy.store(false, Ordering::Release);
                meetings::write_status_in(
                    &root,
                    &MeetingStatus {
                        last_error: err,
                        ..Default::default()
                    },
                );
            });
        }
    }
}

fn copy_recent(text: String) {
    match inject::copy(&text) {
        Ok(()) => tray::notify("Copied to the clipboard", "Paste it with Ctrl+V.", false),
        Err(error) => tray::notify("Phonon could not copy that", &format!("{error:#}"), true),
    }
}
