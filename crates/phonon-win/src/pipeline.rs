//! One dictation pass: wave file in, finished text out.
//!
//! The recogniser runs per pass. The correction model stays resident, because
//! loading three gigabytes of weights for every utterance would dominate the
//! latency a user feels.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};

use crate::asr::Recognizer;
use crate::polish::{Corrector, Route};

/// What one pass produced, and what each stage cost.
#[derive(Debug, Clone)]
pub struct PassResult {
    pub raw: String,
    pub polished: String,
    pub asr_ms: f64,
    pub polish_ms: f64,
}

impl PassResult {
    /// One line for the log: timings and lengths, never the text. On Linux the
    /// autostarted app's stderr lands in the systemd user journal, so a summary
    /// that quoted the dictation wrote every one of them to disk (Ubuntu QA VM,
    /// 2026-11-12: 391 dictations in the persistent journal).
    pub fn summary(&self) -> String {
        format!(
            "asr {:.0} ms, {} chars; correction {:.0} ms, {} chars",
            self.asr_ms,
            self.raw.chars().count(),
            self.polish_ms,
            self.polished.chars().count()
        )
    }
}

/// The notice for a dictation Phonon could not paste, in the words of the Mac's
/// card (macos/Sources/NotPasted.swift): the text is never lost, it waits on the
/// clipboard and in the tray.
pub const NOT_PASTED_TITLE: &str = "Nothing was focused, so Phonon kept your text";
pub const NOT_PASTED_BODY: &str =
    "It's on your clipboard: click a text box and press Ctrl+V. Also in the tray: Copy last dictation.";

/// Why a dictation was kept instead of pasted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeptBecause {
    /// No window to paste into (desktop, taskbar, nothing).
    NothingFocused,
    /// The window that had focus when the key was released has closed since.
    TargetClosed,
    /// The paste itself failed, such as a clipboard held by another app.
    PasteFailed,
}

/// The notice for a dictation Phonon kept instead of pasting: `why`, and
/// `on_clipboard`, whether the text could be left on the clipboard. The text
/// itself is never in the notice: Windows keeps notifications on disk.
/// Returns (title, body).
pub fn kept_notice(why: KeptBecause, on_clipboard: bool) -> (&'static str, &'static str) {
    const BUSY: &str =
        "Another app is holding the clipboard. Your text is in the tray: Copy last dictation.";
    let title = match (why, on_clipboard) {
        (KeptBecause::NothingFocused, _) => NOT_PASTED_TITLE,
        (KeptBecause::TargetClosed, _) => "The window closed, so Phonon kept your text",
        (KeptBecause::PasteFailed, true) => "Phonon could not paste, so it kept your text",
        (KeptBecause::PasteFailed, false) => "The clipboard was busy, so Phonon kept your text",
    };
    (title, if on_clipboard { NOT_PASTED_BODY } else { BUSY })
}

/// Whether to paste into the window in front now, given the window that was in
/// front when the key was released: not when that window has closed since
/// (focus fell to whatever Windows picked next, which the user did not choose;
/// a terminal closed mid-dictation took the paste with it, S2 2026-11-12).
/// A window the user switched to themselves still gets the paste.
pub fn target_closed(had_target: bool, target_still_open: bool) -> bool {
    had_target && !target_still_open
}

/// Whether the foreground window cannot take a paste, so Control-V would drop
/// the text: no window, the desktop (`Progman`, or `WorkerW` once the wallpaper
/// slideshow or Win+D has run), the taskbar on any monitor, or Phonon's own
/// hidden window (focused after a tray-menu stop). Windows only; here so the
/// rule is tested on every platform.
pub fn nowhere_to_paste(class: &str, is_own_process: bool, is_null: bool) -> bool {
    is_null
        || is_own_process
        || matches!(
            class,
            "Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd"
        )
}

/// The warm engine: a located recogniser and a running correction server.
pub struct Engine {
    recognizer: Recognizer,
    corrector: Corrector,
    /// The personal dictionary dictations use (not the startup check).
    dictionary: std::sync::Mutex<crate::dictionary::Live>,
}

impl Engine {
    /// Locate the recogniser and start the correction server. Both must succeed;
    /// recognition without correction is not a supported mode. `backends` is the
    /// tuned-runtime manifest URL (see `backends::DEFAULT_MANIFEST`).
    pub fn start(backends: Option<&str>) -> Result<Self> {
        let mut recognizer =
            Recognizer::installed().context("speech recognition is not installed")?;
        recognizer.load_resident();
        let corrector = Corrector::start(backends).context("correction model did not start")?;
        crate::dictionary::warm();
        Ok(Self {
            recognizer,
            corrector,
            dictionary: std::sync::Mutex::new(crate::dictionary::Live::new(
                crate::dictionary::path(),
            )),
        })
    }

    /// Where the correction model runs, and what the start passed over.
    pub fn route(&self) -> Route {
        self.corrector.route()
    }

    /// Whether the correction model runs on a GPU.
    pub fn on_gpu(&self) -> bool {
        self.corrector.route().on_gpu()
    }

    /// Whether the next correction goes to the fallback server (saturated CPU).
    pub fn lean(&self) -> bool {
        self.corrector.lean()
    }

    /// Start the saturated-CPU fallback corrector now (see `Corrector::start_lean`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub fn start_lean(&self) {
        self.corrector.start_lean();
    }

    /// Call while idle with the machine's busy fraction (see `Corrector::warm`).
    pub fn warm(&self, busy: Option<f64>) {
        self.corrector.warm(busy);
    }

    /// Call at key-down with the machine's busy fraction (see `Corrector::prepare`).
    pub fn prepare(&self, busy: Option<f64>) {
        self.corrector.prepare(busy);
    }

    /// The startup check passed on this engine: keep only the tuned build in use.
    pub fn confirm_backend(&mut self) {
        self.corrector.confirm();
    }

    /// Move the correction model from the GPU to the CPU.
    pub fn fall_back_to_cpu(&mut self) -> Result<()> {
        self.corrector.fall_back_to_cpu()
    }

    /// Linux, while idle: rebuild the speech model if a long dictation grew its memory
    /// (see `Recognizer::shrink_if_grown`). Returns whether a rebuild started.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn shrink_speech_model(&self) -> bool {
        self.recognizer.shrink_if_grown()
    }

    /// Whether `run_samples` can skip the file (the speech model is resident).
    pub fn resident(&self) -> bool {
        self.recognizer.is_resident()
    }

    /// Cheap handle to the shared resident speech model for non-blocking live preview passes.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn recognizer_handle(&self) -> Recognizer {
        self.recognizer.clone()
    }

    /// Run a dictation's captured audio (mono, -1..1) through both stages without
    /// writing a file. Requires a resident speech model (`resident`). A correction
    /// that fails leaves the raw transcript (see `correct_or_raw`).
    pub fn run_samples(&self, sample_rate: u32, samples: &[f32]) -> Result<PassResult> {
        let started = Instant::now();
        let transcript = self
            .recognizer
            .transcribe_samples(sample_rate, samples)
            .ok_or_else(|| anyhow::anyhow!("the speech model is not resident"))?
            .context("transcribe the recording")?;
        let asr_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(self.correct_or_raw(transcript.text, asr_ms, crate::mode::current()))
    }

    /// Run a dictation's wave file through both stages in the writing mode picked
    /// from the tray; like `run`, except that a correction that fails leaves the raw
    /// transcript.
    pub fn dictate(&self, wav: &Path) -> Result<PassResult> {
        let started = Instant::now();
        let transcript = self
            .recognizer
            .transcribe(wav)
            .with_context(|| format!("transcribe {}", wav.display()))?;
        let asr_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(self.correct_or_raw(transcript.text, asr_ms, crate::mode::current()))
    }

    /// Correct a transcript the caller recognised (a streamed dictation, `lx::live`): as
    /// `dictate` after its recognition. `log`: say so in the journal (not for background refines,
    /// which run several times per dictation).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn correct_transcript(
        &self,
        raw: String,
        asr_ms: f64,
        mode: &str,
        log: bool,
    ) -> PassResult {
        if log {
            eprintln!("phonon: correcting in writing mode {mode}");
        }
        self.correct_quietly(raw, asr_ms, mode)
    }

    /// A background refine of a transcript so far (`lx::live`): the corrected text, or an error
    /// (`polish::Aborted` once `abort` is set). Never falls back to the raw text or the CPU.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn refine_abortable(
        &self,
        raw: &str,
        mode: &str,
        abort: &std::sync::atomic::AtomicBool,
    ) -> Result<String> {
        let dictionary = self
            .dictionary
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .current()
            .clone();
        self.corrector
            .correct_abortable(raw, mode, &dictionary, abort)
    }

    /// The corrected text in `mode`, or the raw transcript when correction fails: a
    /// dictation the user spoke is inserted either way, never dropped (the correction
    /// server rejected a 900 s transcript with HTTP 400 before sentence groups,
    /// 2026-11-08).
    fn correct_or_raw(&self, raw: String, asr_ms: f64, mode: &str) -> PassResult {
        // the mode's name only, never the text
        eprintln!("phonon: correcting in writing mode {mode}");
        self.correct_quietly(raw, asr_ms, mode)
    }

    fn correct_quietly(&self, raw: String, asr_ms: f64, mode: &str) -> PassResult {
        let started = Instant::now();
        // the personal dictionary as saved now (re-read when the file changed)
        // a copy, so the lock is not held across the request: a background refine of a streamed
        // dictation (`lx::live`) must not hold up the release's correction
        let dictionary = self
            .dictionary
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .current()
            .clone();
        let polished = match self.corrector.correct_with(&raw, mode, &dictionary) {
            Ok(polished) => polished,
            Err(error) => {
                eprintln!("phonon: correction failed, inserting the raw transcript: {error:#}");
                raw.clone()
            }
        };
        // a dead or hung GPU server moved correction to the CPU: say so where the
        // settings window and `info` look
        if let Some(route) = self.corrector.take_route_change() {
            crate::settings::record_engine(&route);
        }
        PassResult {
            raw,
            polished,
            asr_ms,
            polish_ms: started.elapsed().as_secs_f64() * 1000.0,
        }
    }

    /// Transcribe an audio file through the resident recognizer (for Meeting Notes).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn transcribe_file(&self, wav: &Path) -> Result<String> {
        let transcript = self
            .recognizer
            .transcribe(wav)
            .with_context(|| format!("transcribe {}", wav.display()))?;
        Ok(transcript.text)
    }

    /// Summarize a meeting transcript cleanly using the resident LLM server.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn summarize_meeting(&self, transcript: &str) -> Result<String> {
        if transcript.trim().is_empty() {
            return Ok(String::new());
        }
        let prompt = crate::meetings::summary_prompt(transcript);
        self.corrector.complete_prompt(&prompt, 640)
    }

    /// Run one wave file through both stages in the default mode (minimal), whatever
    /// the tray says: the startup check compares against a fixed answer.
    pub fn run(&self, wav: &Path) -> Result<PassResult> {
        let started = Instant::now();
        let transcript = self
            .recognizer
            .transcribe(wav)
            .with_context(|| format!("transcribe {}", wav.display()))?;
        let asr_ms = started.elapsed().as_secs_f64() * 1000.0;

        let started = Instant::now();
        let polished = self
            .corrector
            .correct(&transcript.text)
            .context("correct the transcript")?;
        let polish_ms = started.elapsed().as_secs_f64() * 1000.0;

        Ok(PassResult {
            raw: transcript.text,
            polished,
            asr_ms,
            polish_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_summary_names_both_stages() {
        let result = PassResult {
            raw: "hello fluid voice".into(),
            polished: "Hello, Fluid Voice.".into(),
            asr_ms: 412.4,
            polish_ms: 980.6,
        };
        let line = result.summary();
        assert_eq!(line, "asr 412 ms, 17 chars; correction 981 ms, 19 chars");
    }

    #[test]
    fn the_summary_carries_no_dictated_text() {
        let result = PassResult {
            raw: "zebra quartz dictation".into(),
            polished: "Zebra quartz dictation, polished.".into(),
            asr_ms: 1.0,
            polish_ms: 2.0,
        };
        let line = result.summary().to_lowercase();
        for word in ["zebra", "quartz", "dictation", "polished"] {
            assert!(!line.contains(word), "{word} reached the log line: {line}");
        }
    }

    #[test]
    fn a_kept_dictation_says_why_and_where_it_is() {
        use KeptBecause::*;
        assert_eq!(
            kept_notice(NothingFocused, true),
            (NOT_PASTED_TITLE, NOT_PASTED_BODY)
        );
        let (title, body) = kept_notice(PasteFailed, false);
        assert!(title.contains("clipboard was busy"));
        assert!(body.contains("Copy last dictation") && !body.contains("Ctrl+V"));
        assert!(kept_notice(TargetClosed, true).0.contains("window closed"));
        // whenever the text is not on the clipboard, the notice points at the tray only
        for why in [NothingFocused, TargetClosed, PasteFailed] {
            assert!(!kept_notice(why, false).1.contains("Ctrl+V"));
            assert!(kept_notice(why, true).1.contains("Ctrl+V"));
        }
    }

    #[test]
    fn a_closed_target_is_not_pasted_into_but_a_chosen_window_is() {
        assert!(target_closed(true, false));
        assert!(!target_closed(true, true));
        // no window was in front at key-up (the desktop check covers that case)
        assert!(!target_closed(false, false));
    }

    #[test]
    fn nowhere_to_paste_is_the_desktop_the_taskbar_or_phonon() {
        assert!(nowhere_to_paste("", false, true));
        assert!(nowhere_to_paste("Progman", false, false));
        assert!(nowhere_to_paste("WorkerW", false, false));
        assert!(nowhere_to_paste("Shell_TrayWnd", false, false));
        assert!(nowhere_to_paste("Shell_SecondaryTrayWnd", false, false));
        assert!(nowhere_to_paste("PhononTrayWindow", true, false));
        assert!(!nowhere_to_paste("Notepad", false, false));
        assert!(!nowhere_to_paste("Chrome_WidgetWin_1", false, false));
        // class names compare exactly, as GetClassNameW returns them
        assert!(!nowhere_to_paste("progman2", false, false));
    }
}
