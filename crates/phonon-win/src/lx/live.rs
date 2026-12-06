//! Streaming dictation on Linux: recognition while the key is held, so the wait after key-up no
//! longer grows with the length of the dictation (SPEC "Streaming refine", the Mac's scheme).
//!
//! While recording, rounds (`crate::stream`) transcribe the recording so far on a background thread,
//! one at a time, as soon as 0.4 s of new audio has arrived. Each round's transcript goes to a
//! background refiner (GPU correction only, so a CPU-only machine does not starve its own rounds)
//! that corrects the newest one; at release the final transcript's correction is taken from it when
//! the transcripts are equal, so the speaker who paused before letting go waits for neither stage.
//! The inserted text never depends on the streaming: the release transcribes what the rounds may
//! still revise, and a correction is the greedy output of the final transcript's prompt.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use anyhow::{anyhow, Result};

use crate::asr::Recognizer;
use crate::pipeline::{Engine, PassResult};
use crate::stream::{Release, Stream};

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn to_f32(pcm: &[i16]) -> Vec<f32> {
    pcm.iter().map(|&s| s as f32 / 32768.0).collect()
}

type Key = (String, String);

/// Corrections of transcripts so far, one at a time on the correction server: a newer transcript
/// replaces one that has not started. At release the final transcript goes to the front: a running
/// refine of an older transcript is aborted within a token (`polish::Aborted`), so the correction
/// the user waits for never shares the GPU with one nobody needs.
struct Refines {
    engine: Arc<Engine>,
    state: Mutex<RefineState>,
    changed: Condvar,
}

#[derive(Default)]
struct RefineState {
    pending: Option<Key>,
    running: Option<(Key, Arc<AtomicBool>)>,
    /// (raw, mode) -> corrected text, or `None` when that correction failed; the last few
    done: Vec<(Key, Option<String>)>,
    worker: bool,
    /// The release took over: no more background work.
    closed: bool,
}

impl RefineState {
    fn finished(&self, key: &Key) -> Option<Option<String>> {
        self.done
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, text)| text.clone())
    }

    fn running(&self, key: &Key) -> bool {
        self.running.as_ref().is_some_and(|(k, _)| k == key)
    }
}

impl Refines {
    fn ensure_worker(self: &Arc<Self>, s: &mut RefineState) {
        if !s.worker {
            s.worker = true;
            let me = Arc::clone(self);
            std::thread::spawn(move || me.work());
        }
    }

    fn submit(self: &Arc<Self>, raw: String, mode: String) {
        if raw.trim().is_empty() {
            return;
        }
        let key = (raw, mode);
        let mut s = lock(&self.state);
        if s.closed || s.running(&key) || s.finished(&key).is_some() {
            return;
        }
        s.pending = Some(key);
        self.ensure_worker(&mut s);
    }

    fn work(&self) {
        loop {
            let (key, abort) = {
                let mut s = lock(&self.state);
                let Some(key) = s.pending.take() else {
                    s.worker = false;
                    s.running = None;
                    self.changed.notify_all();
                    return;
                };
                let abort = Arc::new(AtomicBool::new(false));
                s.running = Some((key.clone(), Arc::clone(&abort)));
                (key, abort)
            };
            let result = self.engine.refine_abortable(&key.0, &key.1, &abort);
            let mut s = lock(&self.state);
            s.running = None;
            match result {
                Ok(text) => s.done.push((key, Some(text))),
                Err(error) if error.is::<crate::polish::Aborted>() => {}
                Err(error) => {
                    eprintln!("phonon: background correction failed: {error:#}");
                    s.done.push((key, None));
                }
            }
            let n = s.done.len();
            if n > 4 {
                s.done.drain(..n - 4);
            }
            self.changed.notify_all();
        }
    }

    /// Release: the correction of `raw` in `mode`, from a refine that finished, is running, or
    /// runs now ahead of everything else. `None` when it failed (the caller corrects the usual way,
    /// which also moves correction to the CPU when the GPU server died).
    fn take(self: &Arc<Self>, raw: &str, mode: &str) -> (Option<String>, bool) {
        let key = (raw.to_string(), mode.to_string());
        let mut s = lock(&self.state);
        s.closed = true;
        let early = s.finished(&key).is_some() || s.running(&key);
        if s.finished(&key).is_none() && !s.running(&key) {
            if let Some((_, abort)) = &s.running {
                abort.store(true, Ordering::Release);
            }
            s.pending = Some(key.clone());
            self.ensure_worker(&mut s);
        }
        loop {
            if let Some(text) = s.finished(&key) {
                return (text, early);
            }
            s = self
                .changed
                .wait(s)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn close(&self) {
        let mut s = lock(&self.state);
        s.closed = true;
        s.pending = None;
        if let Some((_, abort)) = &s.running {
            abort.store(true, Ordering::Release);
        }
    }
}

/// `stream-bench`: replay recordings at 1x through `Live` (as the recorder would feed it, 20 ms at a
/// time), then through the whole-file path, on the same warm engine, and print the cost after the
/// recording's end for each. The release's recorder stop and paste are not in either number.
pub fn bench(wavs: &[std::path::PathBuf], runs: usize) -> Result<()> {
    use std::time::Duration;
    let mut engine = Engine::start(crate::backends::DEFAULT_MANIFEST)?;
    let check = crate::paths::data_root().join("startup.wav");
    std::fs::write(&check, crate::STARTUP_WAV)?;
    crate::startup_check_with_fallback(&mut engine, &check, false)?;
    let engine = Arc::new(engine);
    let mode = crate::mode::current().to_string();
    println!("mode {mode}, correction on GPU: {}", engine.on_gpu());
    println!("run file secs | whole: asr corr total ms | streamed: release, asr corr total ms, early | same raw, same text");
    let (mut old_all, mut new_all) = (Vec::new(), Vec::new());
    for run in 1..=runs {
        for wav in wavs {
            let mut reader = hound::WavReader::open(wav)?;
            if reader.spec().sample_rate != 16_000 || reader.spec().channels != 1 {
                continue;
            }
            let pcm: Vec<i16> = reader.samples::<i16>().collect::<Result<_, _>>()?;
            let secs = pcm.len() as f64 / 16_000.0;
            // streamed first, so its final correction gets no prompt cache from the whole-file run
            let live = Live::start(&engine, false).ok_or_else(|| anyhow!("not resident"))?;
            let t0 = Instant::now();
            for (i, chunk) in pcm.chunks(320).enumerate() {
                let due = t0 + Duration::from_millis(20 * (i as u64 + 1));
                if let Some(wait) = due.checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
                live.feed(chunk);
            }
            let released = live.release(&[], &mode)?;
            let new = &released.result;
            let new_total = new.asr_ms + new.polish_ms;
            let started = Instant::now();
            let raw = engine.transcribe_file(wav)?;
            let asr_ms = started.elapsed().as_secs_f64() * 1000.0;
            let old = engine.correct_transcript(raw, asr_ms, &mode, false);
            let old_total = started.elapsed().as_secs_f64() * 1000.0;
            println!(
                "{run} {} {secs:5.1} | {:5.0} {:5.0} {:6.0} | {:<13} {:5.0} {:5.0} {:6.0} {:<5} | {} {}",
                wav.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
                old.asr_ms,
                old.polish_ms,
                old_total,
                released.release,
                new.asr_ms,
                new.polish_ms,
                new_total,
                released.refined_early,
                old.raw == new.raw,
                old.polished == new.polished,
            );
            old_all.push(old_total);
            new_all.push(new_total);
        }
    }
    let pct = |v: &mut Vec<f64>, q: f64| {
        v.sort_by(|a, b| a.total_cmp(b));
        v.get(((v.len() as f64 - 1.0) * q).round() as usize)
            .copied()
            .unwrap_or(0.0)
    };
    println!(
        "whole-file p50 {:.0} p90 {:.0} ms; streamed p50 {:.0} p90 {:.0} ms; n {}",
        pct(&mut old_all, 0.5),
        pct(&mut old_all, 0.9),
        pct(&mut new_all, 0.5),
        pct(&mut new_all, 0.9),
        new_all.len()
    );
    Ok(())
}

/// One streamed dictation.
pub struct Live {
    stream: Arc<Mutex<Stream>>,
    /// A round is running.
    busy: Arc<(Mutex<bool>, Condvar)>,
    recognizer: Recognizer,
    engine: Arc<Engine>,
    refines: Option<Arc<Refines>>,
    /// The writing mode at key-down, for background refines.
    mode: Arc<Mutex<String>>,
    live_text: bool,
}

/// What the release produced, and what it cost.
pub struct Released {
    pub result: PassResult,
    pub rounds: usize,
    /// "reuse" (no recognition at release) or "window 9.3 s"
    pub release: String,
    /// Waited this long for a round that was running at key-up.
    pub round_wait_ms: f64,
    /// The correction came from a background refine.
    pub refined_early: bool,
}

impl Live {
    /// Start streaming a dictation, or `None` when the speech model is not resident (the
    /// dictation then goes through the file at key-up, as before).
    pub fn start(engine: &Arc<Engine>, live_text: bool) -> Option<Self> {
        if !engine.resident() {
            return None;
        }
        let refines = engine.on_gpu().then(|| {
            Arc::new(Refines {
                engine: Arc::clone(engine),
                state: Mutex::new(RefineState::default()),
                changed: Condvar::new(),
            })
        });
        let mode = Arc::new(Mutex::new(crate::polish::DEFAULT_MODE.to_string()));
        {
            // the focused app decides the mode; asking takes a D-Bus round trip, off this thread
            let mode = Arc::clone(&mode);
            std::thread::spawn(move || *lock(&mode) = crate::mode::current().to_string());
        }
        Some(Self {
            stream: Arc::new(Mutex::new(Stream::new())),
            busy: Arc::new((Mutex::new(false), Condvar::new())),
            recognizer: engine.recognizer_handle(),
            engine: Arc::clone(engine),
            refines,
            mode,
            live_text,
        })
    }

    /// New samples from the recorder; starts a round when one is due and none is running.
    pub fn feed(&self, pcm: &[i16]) {
        let job = {
            let mut stream = lock(&self.stream);
            if !pcm.is_empty() {
                stream.push(&to_f32(pcm));
            }
            let mut busy = lock(&self.busy.0);
            if *busy {
                return;
            }
            let Some(job) = stream.next_round() else {
                return;
            };
            *busy = true;
            job
        };
        let (stream, busy) = (Arc::clone(&self.stream), Arc::clone(&self.busy));
        let recognizer = self.recognizer.clone();
        let refines = self.refines.clone();
        let mode = Arc::clone(&self.mode);
        let live_text = self.live_text;
        std::thread::spawn(move || {
            let words = recognizer.words(&job.samples, job.offset_s);
            match words {
                Some(Ok(words)) => {
                    let text = lock(&stream).apply_round(&job, words);
                    if live_text && !text.is_empty() {
                        super::overlay::set_live_text(&text);
                    }
                    if let Some(refines) = refines {
                        let mode = lock(&mode).clone();
                        refines.submit(text, mode);
                    }
                }
                Some(Err(error)) => eprintln!("phonon: streaming round failed: {error:#}"),
                None => {}
            }
            *lock(&busy.0) = false;
            busy.1.notify_all();
        });
    }

    /// Stop streaming without a result (a discarded dictation).
    pub fn cancel(self) {
        if let Some(r) = &self.refines {
            r.close();
        }
    }

    /// Key-up: `tail` is the audio the stream has not seen; `mode` the writing mode now. Returns
    /// the corrected dictation.
    pub fn release(self, tail: &[i16], mode: &str) -> Result<Released> {
        let started = Instant::now();
        {
            let mut busy = lock(&self.busy.0);
            while *busy {
                busy = self
                    .busy
                    .1
                    .wait(busy)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        let round_wait_ms = started.elapsed().as_secs_f64() * 1000.0;
        let (plan, rounds) = {
            let mut stream = lock(&self.stream);
            if !tail.is_empty() {
                stream.push(&to_f32(tail));
            }
            (stream.release(), stream.rounds)
        };
        let (raw, release) = match plan {
            Release::Reuse(text) => (text, "reuse".to_string()),
            Release::Window(job, plan) => {
                let seconds = job.samples.len() as f64 / crate::stream::RATE as f64;
                let words = self
                    .recognizer
                    .words(&job.samples, job.offset_s)
                    .ok_or_else(|| anyhow!("the speech model is not resident"))??;
                (
                    Stream::released(&plan, &words),
                    format!("window {seconds:.1} s"),
                )
            }
        };
        let asr_ms = started.elapsed().as_secs_f64() * 1000.0;
        let (polished, refined_early) = match &self.refines {
            // empty: nothing to correct; the usual path returns it as it is
            Some(refines) if !raw.trim().is_empty() => refines.take(&raw, mode),
            _ => (None, false),
        };
        let result = match polished {
            Some(polished) => {
                eprintln!("phonon: correcting in writing mode {mode}");
                PassResult {
                    raw,
                    polished,
                    asr_ms,
                    polish_ms: started.elapsed().as_secs_f64() * 1000.0 - asr_ms,
                }
            }
            None => self.engine.correct_transcript(raw, asr_ms, mode, true),
        };
        Ok(Released {
            result,
            rounds,
            release,
            round_wait_ms,
            refined_early,
        })
    }
}
