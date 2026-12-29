//! Transcribe a dictation while it is spoken, with whole-recording quality at release.
//!
//! A port of the Mac's `sidecar/stream_asr.py` with its `SCHEME` and `sidecar/stream_vad.py`
//! (SPEC "Streaming refine"): while the key is held, rounds transcribe the whole recording so far
//! (past 60 s of pending audio a round commits its words up to 2 s before its end, and later rounds
//! keep 20 s of left context). At key release only `[t_cut - 8 s, end]` is transcribed, where
//! `t_cut` is the end of the last round minus 2 s, and its words after `t_cut` replace the round's;
//! when only silence followed the last round, the release is that round's transcript and needs no
//! recognition at all. The Mac measured this scheme against whole-file ASR on 1,351 public clips:
//! +0.0009 WER [-0.0006, +0.0023], and +0.0005 [-0.0010, +0.0019] with the quiet reuse.
//!
//! This module is the bookkeeping only: the caller runs the recogniser on the jobs it hands out
//! (`lx::live`), so the rules are tested without a model.

use crate::asr::Word;

/// 20 ms at 16 kHz.
pub const FRAME: usize = 320;
pub const RATE: usize = 16_000;
const FRAME_S: f64 = 0.02;

/// `SCHEME` in `sidecar/stream_asr.py`, in 20 ms frames.
const BEFORE_F: usize = 1000; // 20 s of left context for rounds after a commit
const SOFT_MAX_F: usize = 3000; // commit past 60 s of pending audio
const SOFT_OVERLAP_F: usize = 100; // 2 s
const RELEASE_BEFORE_F: usize = 400; // 8 s
const RELEASE_OVERLAP_F: usize = 100; // 2 s
const QUIET_F: usize = 5; // 0.1 s: release = the last round when only silence followed it
/// A round needs at least this much pending audio (0.5 s).
const MIN_ROUND_F: usize = 25;
/// The Mac's chunk: a new round once this much audio arrived since the last one (0.4 s).
pub const ROUND_EVERY_F: usize = 20;

/// The causal energy VAD of `sidecar/stream_vad.py` without pause cuts (`SCHEME` has none): a frame is
/// speech when its level is above max(noise floor + 12 dB, -55 dBFS), with three frames of hangover;
/// the floor is the 10th percentile of the last 30 s of frame levels, refreshed every 10 frames.
#[derive(Debug, Default)]
struct Vad {
    pending: Vec<f32>,
    hist: Vec<f64>,
    floor: Option<f64>,
    hang: u32,
    mask: Vec<bool>,
}

/// numpy's default (linear) percentile of unsorted `values`, `q` in 0..=100.
fn percentile(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

impl Vad {
    fn feed(&mut self, audio: &[f32]) {
        self.pending.extend_from_slice(audio);
        let n = self.pending.len() / FRAME;
        for f in 0..n {
            let x = &self.pending[f * FRAME..(f + 1) * FRAME];
            let mean = x.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / FRAME as f64;
            let db = 20.0 * ((mean + 1e-12).sqrt() + 1e-9).log10();
            let i = self.hist.len();
            self.hist.push(db);
            if i.is_multiple_of(10) || self.floor.is_none() {
                let from = self.hist.len().saturating_sub(1500);
                self.floor = Some(percentile(&self.hist[from..], 10.0));
            }
            let thr = (self.floor.unwrap_or(-120.0) + 12.0).max(-55.0);
            let speech = if db > thr {
                self.hang = 3;
                true
            } else if self.hang > 0 {
                self.hang -= 1;
                true
            } else {
                false
            };
            self.mask.push(speech);
        }
        self.pending.drain(..n * FRAME);
    }

    fn has_speech(&self, start: usize, end: usize) -> bool {
        let end = end.min(self.mask.len());
        start < end && self.mask[start..end].iter().any(|&s| s)
    }
}

#[derive(Debug, Clone)]
struct Piece {
    text: String,
}

#[derive(Debug, Clone)]
struct Round {
    pend: usize,
    end_f: usize,
    pieces: usize,
    words: Vec<Word>,
}

/// One recogniser pass for the caller to run: `samples` start at `offset_s` of the recording.
#[derive(Debug, Clone)]
pub struct Job {
    pub samples: Vec<f32>,
    pub offset_s: f64,
    pend: usize,
    end_f: usize,
    pieces: usize,
}

/// What the release needs.
#[derive(Debug)]
pub enum Release {
    /// Only silence since the last round: its transcript is final, no recognition.
    Reuse(String),
    /// Transcribe `job`, then `Stream::released(plan, words)`.
    Window(Job, Plan),
}

/// How the release window's words join what came before.
#[derive(Debug)]
pub struct Plan {
    prefix: String,
    from_f: usize,
    end_f: usize,
    /// The last round's words from `from_f` on, kept when the window hears none.
    fallback: String,
}

fn select(words: &[Word], start_f: usize, end_f: usize) -> String {
    let (a, b) = (start_f as f64 * FRAME_S, end_f as f64 * FRAME_S);
    words
        .iter()
        .filter(|w| a - 1e-9 <= w.start && w.start < b - 1e-9)
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn join<'a>(texts: impl IntoIterator<Item = &'a str>) -> String {
    texts
        .into_iter()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The state of one dictation's stream.
#[derive(Debug, Default)]
pub struct Stream {
    audio: Vec<f32>,
    vad: Vad,
    pieces: Vec<Piece>,
    /// End of the last piece, in frames: everything after it is pending.
    pend: usize,
    last_round: Option<Round>,
    /// Frames heard when the last round was handed out.
    round_at: usize,
    pub rounds: usize,
}

impl Stream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, samples: &[f32]) {
        self.audio.extend_from_slice(samples);
        self.vad.feed(samples);
    }

    /// Audio so far, in frames (a partial frame counts).
    pub fn frames(&self) -> usize {
        self.audio.len().div_ceil(FRAME)
    }

    pub fn seconds(&self) -> f64 {
        self.audio.len() as f64 / RATE as f64
    }

    fn committed(&self, k: usize) -> String {
        join(self.pieces[..k].iter().map(|p| p.text.as_str()))
    }

    fn job(&self, start_f: usize, end_f: usize) -> Job {
        let a = (start_f * FRAME).min(self.audio.len());
        let b = (end_f * FRAME).min(self.audio.len());
        Job {
            samples: self.audio[a..b].to_vec(),
            offset_s: start_f as f64 * FRAME_S,
            pend: self.pend,
            end_f,
            pieces: self.pieces.len(),
        }
    }

    /// Every frame since just before the last round's end is silence to the VAD and far below speech:
    /// under the recording's 5th percentile frame level plus a tenth of the way to its 95th
    /// (`_quiet_after_round` in stream_asr.py).
    fn quiet_after_round(&self) -> bool {
        let Some(round) = &self.last_round else {
            return false;
        };
        let h = &self.vad.hist;
        let f = round.end_f.saturating_sub(QUIET_F);
        if f >= h.len() || self.vad.has_speech(f, h.len()) {
            return false;
        }
        let lv: Vec<f64> = h.iter().map(|db| 10f64.powf(db / 20.0)).collect();
        let (lo, hi) = (percentile(&lv, 5.0), percentile(&lv, 95.0));
        lv[f..].iter().cloned().fold(f64::MIN, f64::max) < lo + 0.1 * (hi - lo)
    }

    /// The next round, if one is due: at least `ROUND_EVERY_F` new frames since the last one, enough
    /// pending audio, speech heard, and not only silence since the last round (the Mac's quiet skip).
    pub fn next_round(&mut self) -> Option<Job> {
        let have = self.frames();
        if have < self.round_at + ROUND_EVERY_F
            || have - self.pend < MIN_ROUND_F
            || !self.vad.has_speech(0, have)
            || self.quiet_after_round()
        {
            return None;
        }
        self.round_at = have;
        Some(self.job(self.pend.saturating_sub(BEFORE_F), have))
    }

    /// A round's words are in: returns the transcript so far.
    pub fn apply_round(&mut self, job: &Job, words: Vec<Word>) -> String {
        // rounds run one at a time and only rounds commit, so the stream is as the job left it
        debug_assert_eq!((job.pend, job.pieces), (self.pend, self.pieces.len()));
        let (pend, have) = (job.pend, job.end_f);
        let so_far = join([
            self.committed(job.pieces).as_str(),
            select(&words, pend, have).as_str(),
        ]);
        let c = have.saturating_sub(SOFT_OVERLAP_F);
        if have - pend > SOFT_MAX_F && c >= pend + MIN_ROUND_F {
            self.pieces.push(Piece {
                text: select(&words, pend, c),
            });
            self.pend = c;
        }
        self.rounds += 1;
        self.last_round = Some(Round {
            pend,
            end_f: have,
            pieces: job.pieces,
            words,
        });
        so_far
    }

    /// Key release: what is left to transcribe (`finish` in stream_asr.py).
    pub fn release(&self) -> Release {
        let end = self.frames();
        if let Some(r) = &self.last_round {
            let t_cut = r.end_f.saturating_sub(RELEASE_OVERLAP_F);
            if t_cut >= r.pend + MIN_ROUND_F {
                if self.quiet_after_round() {
                    return Release::Reuse(join([
                        self.committed(r.pieces).as_str(),
                        select(&r.words, r.pend, end).as_str(),
                    ]));
                }
                // always the window, even when the VAD hears nothing after the cut: its floor can
                // sit at speech level and under-detect
                let start = t_cut.saturating_sub(RELEASE_BEFORE_F);
                if start == 0 && r.pieces == 0 {
                    // The window is the whole recording (under about 10 s): every word from it,
                    // which is exactly the whole-file transcript. The round's words before the cut
                    // heard less of what followed them: 3 of 12 such releases differed from the
                    // whole-file transcript in a 1x replay of the owner's dictations (2026-12-06).
                    return Release::Window(
                        self.job(0, end),
                        Plan {
                            prefix: String::new(),
                            from_f: 0,
                            end_f: end,
                            fallback: select(&r.words, 0, end),
                        },
                    );
                }
                let prefix = join([
                    self.committed(r.pieces).as_str(),
                    select(&r.words, r.pend, t_cut).as_str(),
                ]);
                return Release::Window(
                    self.job(start, end),
                    Plan {
                        prefix,
                        from_f: t_cut,
                        end_f: end,
                        fallback: select(&r.words, t_cut, end),
                    },
                );
            }
        }
        // no usable round: the open stretch, whatever the VAD says
        let prefix = self.committed(self.pieces.len());
        Release::Window(
            self.job(self.pend.saturating_sub(BEFORE_F), end),
            Plan {
                prefix,
                from_f: self.pend,
                end_f: end,
                fallback: String::new(),
            },
        )
    }

    /// The final transcript from the release window's words.
    pub fn released(plan: &Plan, words: &[Word]) -> String {
        let heard = select(words, plan.from_f, plan.end_f.max(plan.from_f) + 1);
        let tail = if heard.is_empty() {
            &plan.fallback
        } else {
            &heard
        };
        join([plan.prefix.as_str(), tail.as_str()])
    }

    /// Everything heard, for the WAV-less fallback and history.
    pub fn samples(&self) -> &[f32] {
        &self.audio
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speech-like noise (a loud square-ish wave) or silence (tiny noise), `seconds` long.
    fn sound(loud: bool, seconds: f64) -> Vec<f32> {
        let n = (seconds * RATE as f64) as usize;
        (0..n)
            .map(|i| {
                let jitter = ((i * 7919) % 13) as f32 / 13.0 - 0.5;
                if loud {
                    0.3 * if (i / 40) % 2 == 0 { 1.0 } else { -1.0 } + 0.05 * jitter
                } else {
                    0.0005 * jitter
                }
            })
            .collect()
    }

    /// A fake recogniser: one word per 0.5 s of audio, named by its absolute half-second, so a
    /// splice that drops or repeats a word shows up in the text.
    fn fake_words(job: &Job) -> Vec<Word> {
        // a consistent recogniser: word k starts at k * 0.5 s of the recording, whatever the window
        let end = job.offset_s + job.samples.len() as f64 / RATE as f64;
        let first = (job.offset_s * 2.0 - 1e-9).ceil().max(0.0) as usize;
        (first..)
            .map(|k| (k, k as f64 * 0.5))
            .take_while(|&(_, start)| start + 0.5 <= end + 1e-9)
            .map(|(k, start)| Word {
                text: format!("w{k}"),
                start,
            })
            .collect()
    }

    /// A stream that heard the moment between key press and the first word, as a real one does: the
    /// VAD's noise floor starts at the first frames' level.
    fn started() -> Stream {
        let mut s = Stream::new();
        s.push(&sound(false, 0.6));
        s
    }

    fn whole(seconds: f64) -> String {
        let n = (seconds * 2.0) as usize;
        (0..n)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    #[test]
    fn percentile_matches_numpy_linear() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5);
        assert_eq!(percentile(&[5.0], 10.0), 5.0);
        assert!((percentile(&[0.0, 10.0], 10.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn no_round_before_speech() {
        let mut s = Stream::new();
        s.push(&sound(false, 2.0));
        assert!(s.next_round().is_none());
        s.push(&sound(true, 1.0));
        assert!(s.next_round().is_some());
    }

    #[test]
    fn the_release_window_splices_without_dropping_or_repeating_words() {
        let mut s = started();
        // 12 s of speech in 0.4 s chunks, a round whenever one is due (as if rounds were instant)
        for _ in 0..30 {
            s.push(&sound(true, 0.4));
            if let Some(job) = s.next_round() {
                let words = fake_words(&job);
                s.apply_round(&job, words);
            }
        }
        // 0.3 s more speech after the last round, then release mid-word
        s.push(&sound(true, 0.3));
        match s.release() {
            Release::Window(job, plan) => {
                // the window starts 8 s before the cut, not at 0
                assert!(job.offset_s > 0.0, "{}", job.offset_s);
                let text = Stream::released(&plan, &fake_words(&job));
                assert_eq!(text, whole(s.seconds()));
            }
            Release::Reuse(_) => panic!("speech after the last round must be transcribed"),
        }
    }

    #[test]
    fn an_empty_release_window_keeps_the_last_rounds_words() {
        // 6 s: the window is the whole recording; 12 s: it starts mid-recording
        for chunks in [15, 30] {
            let mut s = started();
            let mut last = String::new();
            for _ in 0..chunks {
                s.push(&sound(true, 0.4));
                if let Some(job) = s.next_round() {
                    last = s.apply_round(&job, fake_words(&job));
                }
            }
            s.push(&sound(true, 0.3));
            let Release::Window(_, plan) = s.release() else {
                panic!("speech to the end");
            };
            assert!(!last.is_empty());
            assert_eq!(Stream::released(&plan, &[]), last);
        }
    }

    #[test]
    fn a_short_dictation_is_transcribed_whole_at_release() {
        let mut s = started();
        let mut rounds_said = String::new();
        for _ in 0..15 {
            s.push(&sound(true, 0.4));
            if let Some(job) = s.next_round() {
                // rounds that hear the first word differently than the whole file does
                let mut words = fake_words(&job);
                if let Some(first) = words.first_mut() {
                    first.text = "round".into();
                }
                rounds_said = s.apply_round(&job, words);
            }
        }
        assert!(rounds_said.starts_with("round"));
        s.push(&sound(true, 0.3));
        let Release::Window(job, plan) = s.release() else {
            panic!("speech to the end");
        };
        // 6.9 s: the window is the whole recording, and nothing of the rounds is kept
        assert_eq!(job.offset_s, 0.0);
        assert_eq!(job.samples.len(), s.samples().len());
        assert_eq!(
            Stream::released(&plan, &fake_words(&job)),
            whole(s.seconds())
        );
    }

    #[test]
    fn silence_after_the_last_round_reuses_it() {
        let mut s = started();
        let mut last = String::new();
        for _ in 0..10 {
            s.push(&sound(true, 0.4));
            if let Some(job) = s.next_round() {
                last = s.apply_round(&job, fake_words(&job));
            }
        }
        // the speaker stops; a round hears the pause, then key-up after more silence
        for _ in 0..3 {
            s.push(&sound(false, 0.4));
            if let Some(job) = s.next_round() {
                last = s.apply_round(&job, fake_words(&job));
            }
        }
        // the quiet skip: no more rounds over the silence
        assert!(s.next_round().is_none());
        assert!(s.rounds >= 10, "{}", s.rounds);
        match s.release() {
            Release::Reuse(text) => assert_eq!(text, last),
            Release::Window(..) => panic!("only silence followed the round"),
        }
    }

    #[test]
    fn long_dictations_commit_and_keep_rounds_bounded() {
        let mut s = started();
        let mut longest = 0.0f64;
        for _ in 0..(150.0 / 0.4) as usize {
            s.push(&sound(true, 0.4));
            if let Some(job) = s.next_round() {
                longest = longest.max(job.samples.len() as f64 / RATE as f64);
                s.apply_round(&job, fake_words(&job));
            }
        }
        // no window past 60 s pending + 20 s of left context + one chunk
        assert!(longest <= 80.4 + 0.41, "{longest}");
        assert!(!s.pieces.is_empty());
        let Release::Window(job, plan) = s.release() else {
            panic!("speech to the end");
        };
        assert!(job.samples.len() as f64 / (RATE as f64) < 11.0);
        assert_eq!(
            Stream::released(&plan, &fake_words(&job)),
            whole(s.seconds())
        );
    }

    #[test]
    fn a_release_without_any_round_transcribes_everything() {
        let mut s = Stream::new();
        s.push(&sound(true, 0.3));
        let Release::Window(job, plan) = s.release() else {
            panic!("nothing to reuse");
        };
        assert_eq!(job.offset_s, 0.0);
        assert_eq!(job.samples.len(), s.samples().len());
        assert_eq!(Stream::released(&plan, &fake_words(&job)), "");
    }
}
