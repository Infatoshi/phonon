//! Dual-stream PipeWire meeting capture (`mic.wav` + `system.wav`) and
//! rolling live-transcription chunk extraction for Linux.

#![allow(dead_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

pub const SAMPLE_RATE: usize = 16_000;
const MIN_SPAN_SAMPLES: usize = SAMPLE_RATE * 8;
const MAX_SPAN_SAMPLES: usize = SAMPLE_RATE * 12;
const TARGET_SPAN_SAMPLES: usize = SAMPLE_RATE * 10;
const LIVE_TAIL_GUARD_SAMPLES: usize = SAMPLE_RATE / 2;
const MIN_SPEECH_RMS: f32 = 0.0025;
const MIN_SPEECH_PEAK: f32 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeetingTrack {
    Mic,
    System,
}

impl MeetingTrack {
    pub fn speaker_label(self) -> &'static str {
        match self {
            Self::Mic => "You",
            Self::System => "Remote",
        }
    }
}

#[derive(Clone, Debug)]
pub struct AudioSpan {
    pub track: MeetingTrack,
    pub start_sample: usize,
    pub samples: Vec<f32>,
}

impl AudioSpan {
    pub fn start_ms(&self) -> u64 {
        (self.start_sample as u64 * 1000) / SAMPLE_RATE as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptEntry {
    pub offset_ms: u64,
    pub track: MeetingTrack,
    pub text: String,
}

/// Format chronologically sorted `TranscriptEntry` records into `transcript.txt`.
pub fn format_transcript(entries: &[TranscriptEntry]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| (e.offset_ms, matches!(e.track, MeetingTrack::Mic)));

    let has_mic = sorted.iter().any(|e| e.track == MeetingTrack::Mic);
    let has_sys = sorted.iter().any(|e| e.track == MeetingTrack::System);
    let label_both = has_mic && has_sys;

    let mut lines: Vec<String> = Vec::with_capacity(sorted.len());
    for entry in sorted {
        let clean = entry.text.trim();
        if clean.is_empty() {
            continue;
        }
        if label_both {
            lines.push(format!("{}: {}", entry.track.speaker_label(), clean));
        } else {
            lines.push(clean.to_string());
        }
    }
    lines.join("\n")
}

pub struct DualMeetingCapture {
    pub dir: PathBuf,
    pub mic_path: PathBuf,
    pub system_path: PathBuf,
    mic_child: Option<Child>,
    system_child: Option<Child>,
    mic_cursor: usize,
    system_cursor: usize,
    pub monitor_target: Option<String>,
}

impl DualMeetingCapture {
    pub fn start(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let mic_path = dir.join("mic.wav");
        let system_path = dir.join("system.wav");

        let mic_child = spawn_recorder(None, &mic_path).context("start mic meeting recorder")?;
        let monitor_target = default_monitor_target();
        let system_child = monitor_target.as_deref().and_then(|target| {
            match spawn_recorder(Some(target), &system_path) {
                Ok(child) => Some(child),
                Err(err) => {
                    eprintln!("phonon meeting: system monitor capture unavailable ({err:#})");
                    None
                }
            }
        });

        Ok(Self {
            dir: dir.to_path_buf(),
            mic_path,
            system_path,
            mic_child: Some(mic_child),
            system_child,
            mic_cursor: 0,
            system_cursor: 0,
            monitor_target,
        })
    }

    /// Extract ready 10s speech spans from both tracks without disturbing active recording.
    pub fn take_ready_spans(&mut self, final_flush: bool) -> Vec<AudioSpan> {
        let mut out = Vec::new();
        out.extend(drain_track_spans(
            MeetingTrack::Mic,
            &self.mic_path,
            &mut self.mic_cursor,
            final_flush,
        ));
        if self.system_path.exists() {
            out.extend(drain_track_spans(
                MeetingTrack::System,
                &self.system_path,
                &mut self.system_cursor,
                final_flush,
            ));
        }
        out.sort_by_key(|s| s.start_sample);
        out
    }

    /// Gracefully stop both PipeWire capture children, flush final spans, and mix `audio.wav`.
    pub fn stop_and_mix(&mut self) -> Result<(Vec<AudioSpan>, PathBuf)> {
        stop_child(&mut self.mic_child);
        stop_child(&mut self.system_child);

        let final_spans = self.take_ready_spans(true);
        let mixed_path = self.dir.join("audio.wav");
        mix_wav_tracks(&self.mic_path, &self.system_path, &mixed_path)?;
        Ok((final_spans, mixed_path))
    }
}

impl Drop for DualMeetingCapture {
    fn drop(&mut self) {
        stop_child(&mut self.mic_child);
        stop_child(&mut self.system_child);
    }
}

fn default_monitor_target() -> Option<String> {
    let out = Command::new("pactl")
        .args(["get-default-sink"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sink = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if sink.is_empty() {
        None
    } else {
        Some(sink)
    }
}

fn spawn_recorder(sink_target: Option<&str>, wav_path: &Path) -> Result<Child> {
    if which_exists("pw-record") {
        let mut cmd = Command::new("pw-record");
        cmd.args(["--rate", "16000", "--channels", "1", "--format", "s16"]);
        if let Some(sink) = sink_target {
            cmd.args(["-P", "stream.capture.sink=true", "--target", sink]);
        }
        cmd.arg(wav_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        return cmd.spawn().context("spawn pw-record");
    }

    let mut cmd = Command::new("parecord");
    cmd.args([
        "--rate=16000",
        "--channels=1",
        "--format=s16le",
        "--file-format=wav",
    ]);
    if let Some(sink) = sink_target {
        cmd.arg(format!("--device={sink}.monitor"));
    }
    cmd.arg(wav_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    cmd.spawn().context("spawn parecord")
}

fn which_exists(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(bin).is_file()))
        .unwrap_or(false)
}

fn stop_child(slot: &mut Option<Child>) {
    let Some(mut child) = slot.take() else {
        return;
    };
    let pid = child.id();
    let _ = Command::new("kill")
        .args(["-INT", &pid.to_string()])
        .status();

    let deadline = Instant::now() + Duration::from_millis(900);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
        }
    }
}

/// Find the byte offset of the PCM `"data"` payload inside a WAV file.
pub fn find_wav_data_offset(file: &mut File) -> Option<u64> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut head = [0u8; 4096];
    let n = file.read(&mut head).ok()?;
    if n < 44 || &head[0..4] != b"RIFF" || &head[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    while pos + 8 <= n {
        let id = &head[pos..pos + 4];
        let size = u32::from_le_bytes(head[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        if id == b"data" {
            return Some(pos as u64);
        }
        pos = pos.saturating_add(size).saturating_add(size % 2);
    }
    None
}

pub fn read_wav_pcm_slice(path: &Path, start_sample: usize, end_sample: Option<usize>) -> Vec<i16> {
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    let Ok(meta) = file.metadata() else {
        return Vec::new();
    };
    let Some(data_offset) = find_wav_data_offset(&mut file) else {
        return Vec::new();
    };
    let pcm_bytes = meta.len().saturating_sub(data_offset);
    let total_samples = (pcm_bytes / 2) as usize;
    let clamped_start = start_sample.min(total_samples);
    let clamped_end = end_sample.unwrap_or(total_samples).min(total_samples);
    if clamped_end <= clamped_start {
        return Vec::new();
    }
    let byte_start = data_offset + (clamped_start as u64) * 2;
    let byte_len = (clamped_end - clamped_start) * 2;
    if file.seek(SeekFrom::Start(byte_start)).is_err() {
        return Vec::new();
    }
    let mut raw = vec![0u8; byte_len];
    if file.read_exact(&mut raw).is_err() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(byte_len / 2);
    for i in 0..(byte_len / 2) {
        out.push(i16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
    }
    out
}

fn available_samples(path: &Path) -> usize {
    let Ok(mut file) = File::open(path) else {
        return 0;
    };
    let Ok(meta) = file.metadata() else {
        return 0;
    };
    let Some(data_offset) = find_wav_data_offset(&mut file) else {
        return 0;
    };
    (meta.len().saturating_sub(data_offset) / 2) as usize
}

fn drain_track_spans(
    track: MeetingTrack,
    path: &Path,
    cursor: &mut usize,
    final_flush: bool,
) -> Vec<AudioSpan> {
    let total = available_samples(path);
    let safe_end = if final_flush {
        total
    } else {
        total.saturating_sub(LIVE_TAIL_GUARD_SAMPLES)
    };
    let mut out = Vec::new();

    while safe_end.saturating_sub(*cursor) >= MIN_SPAN_SAMPLES {
        let avail = safe_end - *cursor;
        if !final_flush && avail < MAX_SPAN_SAMPLES {
            // Wait until either we have MAX_SPAN_SAMPLES to find a quiet boundary
            // or a natural quiet split passes.
            if avail < TARGET_SPAN_SAMPLES {
                break;
            }
        }

        let probe_end = (*cursor + MAX_SPAN_SAMPLES).min(safe_end);
        let pcm = read_wav_pcm_slice(path, *cursor, Some(probe_end));
        if pcm.is_empty() {
            break;
        }
        let cut_rel = if probe_end - *cursor <= MIN_SPAN_SAMPLES {
            pcm.len()
        } else {
            quiet_split_index(&pcm, MIN_SPAN_SAMPLES, pcm.len().min(MAX_SPAN_SAMPLES))
        };
        let chunk_pcm = &pcm[..cut_rel];
        let start_sample = *cursor;
        *cursor += cut_rel;

        if has_speech_energy(chunk_pcm) {
            out.push(AudioSpan {
                track,
                start_sample,
                samples: chunk_pcm.iter().map(|&s| s as f32 / 32768.0).collect(),
            });
        }
        if !final_flush && safe_end.saturating_sub(*cursor) < MIN_SPAN_SAMPLES {
            break;
        }
    }

    if final_flush && total > *cursor {
        let pcm = read_wav_pcm_slice(path, *cursor, Some(total));
        let start_sample = *cursor;
        *cursor = total;
        if pcm.len() >= SAMPLE_RATE / 4 && has_speech_energy(&pcm) {
            out.push(AudioSpan {
                track,
                start_sample,
                samples: pcm.iter().map(|&s| s as f32 / 32768.0).collect(),
            });
        }
    }

    out
}

/// Find the lowest-energy 40 ms window inside `[min_idx..max_idx]` so cuts avoid mid-word splits.
fn quiet_split_index(pcm: &[i16], min_idx: usize, max_idx: usize) -> usize {
    let win = (SAMPLE_RATE / 25).max(160); // 40 ms
    let lo = min_idx.min(pcm.len());
    let hi = max_idx.min(pcm.len());
    if hi <= lo + win {
        return hi;
    }
    let mut best_idx = hi.min(TARGET_SPAN_SAMPLES).max(lo);
    let mut best_energy = u64::MAX;
    let step = win / 2;
    let mut idx = lo;
    while idx + win <= hi {
        let energy: u64 = pcm[idx..idx + win]
            .iter()
            .map(|&s| (s as i64 * s as i64) as u64)
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_idx = idx + win / 2;
        }
        idx += step;
    }
    best_idx
}

pub fn has_speech_energy(pcm: &[i16]) -> bool {
    if pcm.is_empty() {
        return false;
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0i32;
    for &s in pcm {
        let a = (s as i32).abs();
        if a > peak {
            peak = a;
        }
        let f = s as f64 / 32768.0;
        sum_sq += f * f;
    }
    let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
    let peak_norm = peak as f32 / 32768.0;
    rms >= MIN_SPEECH_RMS || peak_norm >= MIN_SPEECH_PEAK
}

/// Write mono 16 kHz s16le WAV file.
pub fn write_wav_mono(path: &Path, samples: &[i16]) -> Result<()> {
    let mut f = File::create(path)?;
    let data_bytes = (samples.len() * 2) as u32;
    let riff_bytes = 36u32.saturating_add(data_bytes);
    f.write_all(b"RIFF")?;
    f.write_all(&riff_bytes.to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&(SAMPLE_RATE as u32).to_le_bytes())?;
    f.write_all(&((SAMPLE_RATE as u32) * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut raw = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        raw.extend_from_slice(&s.to_le_bytes());
    }
    f.write_all(&raw)?;
    Ok(())
}

/// Mix `mic_wav` and optional `sys_wav` sample-for-sample into `out_wav` (`16 kHz` mono s16).
pub fn mix_wav_tracks(mic_wav: &Path, sys_wav: &Path, out_wav: &Path) -> Result<()> {
    let mic = read_wav_pcm_slice(mic_wav, 0, None);
    let sys = read_wav_pcm_slice(sys_wav, 0, None);
    let len = mic.len().max(sys.len());
    let mut mixed = Vec::with_capacity(len);
    for i in 0..len {
        let a = mic.get(i).copied().unwrap_or(0) as i32;
        let b = sys.get(i).copied().unwrap_or(0) as i32;
        mixed.push((a + b).clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }
    write_wav_mono(out_wav, &mixed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "phonon-meeting-audio-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn mixes_mic_and_system_wavs_with_saturation() {
        let dir = scratch("mix");
        let mic = dir.join("mic.wav");
        let sys = dir.join("system.wav");
        let out = dir.join("audio.wav");

        write_wav_mono(&mic, &[1000, 25_000, -1000]).unwrap();
        write_wav_mono(&sys, &[500, 20_000, -500, 300]).unwrap();
        mix_wav_tracks(&mic, &sys, &out).unwrap();

        let mixed = read_wav_pcm_slice(&out, 0, None);
        assert_eq!(mixed, vec![1500, i16::MAX, -1500, 300]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extracts_ready_spans_and_skips_silence() {
        let dir = scratch("spans");
        let track = dir.join("system.wav");

        let mut samples = vec![0i16; SAMPLE_RATE * 11];
        // Silent 11s track emits zero speech spans.
        write_wav_mono(&track, &samples).unwrap();
        let mut cursor = 0;
        let none = drain_track_spans(MeetingTrack::System, &track, &mut cursor, false);
        assert!(none.is_empty());
        assert!(cursor >= MIN_SPAN_SAMPLES);

        // Append loud 4s remote speech tail and final-flush.
        let speech: Vec<i16> = (0..SAMPLE_RATE * 4)
            .map(|i| if (i / 10) % 2 == 0 { 6000 } else { -6000 })
            .collect();
        samples.extend(speech);
        write_wav_mono(&track, &samples).unwrap();
        let spans = drain_track_spans(MeetingTrack::System, &track, &mut cursor, true);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].track, MeetingTrack::System);
        assert!(!spans[0].samples.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn formats_dual_channel_chronologically() {
        let entries = vec![
            TranscriptEntry {
                offset_ms: 12_000,
                track: MeetingTrack::Mic,
                text: "Sounds good, ship it.".into(),
            },
            TranscriptEntry {
                offset_ms: 2_000,
                track: MeetingTrack::System,
                text: "Can you hear me cleanly?".into(),
            },
        ];
        let text = format_transcript(&entries);
        assert_eq!(
            text,
            "Remote: Can you hear me cleanly?\nYou: Sounds good, ship it."
        );
    }

    #[test]
    #[ignore]
    fn live_pipewire_dual_stream_and_asr_e2e() {
        let dir = PathBuf::from("/tmp/phonon_meeting_e2e_test");
        let _ = std::fs::remove_dir_all(&dir);
        let mut cap = DualMeetingCapture::start(&dir).expect("start dual capture");
        std::thread::sleep(Duration::from_millis(250));

        // Feed real spoken audio through the default sink so system.wav captures monitor output.
        let rec_dir = crate::paths::data_root().join("recordings");
        let speech_wav = std::fs::read_dir(&rec_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
            .filter_map(|p| std::fs::metadata(&p).ok().map(|m| (m.len(), p)))
            .filter(|(len, _)| *len >= 64_000 && *len <= 300_000)
            .map(|(_, p)| p)
            .next()
            .expect("expected a recorded sample wav under recordings/");
        let sink = default_monitor_target().expect("default monitor");
        let status = Command::new("pw-play")
            .args(["--target", &sink])
            .arg(speech_wav)
            .status()
            .expect("pw-play");
        assert!(status.success());

        std::thread::sleep(Duration::from_millis(300));
        let (final_spans, mixed) = cap.stop_and_mix().expect("stop and mix");
        let sys_pcm = read_wav_pcm_slice(&cap.system_path, 0, None);
        let mic_pcm = read_wav_pcm_slice(&cap.mic_path, 0, None);
        let mix_pcm = read_wav_pcm_slice(&mixed, 0, None);
        assert!(
            sys_pcm.len() > SAMPLE_RATE * 2,
            "system.wav too short: {}",
            sys_pcm.len()
        );
        assert!(
            mic_pcm.len() > SAMPLE_RATE * 2,
            "mic.wav too short: {}",
            mic_pcm.len()
        );
        assert!(mix_pcm.len() >= sys_pcm.len());
        assert!(
            final_spans.iter().any(|s| s.track == MeetingTrack::System),
            "expected system track speech span"
        );

        // Verify real Parakeet ASR transcribes the recorded PipeWire remote-call track!
        let mut engine = crate::pipeline::Engine::start(None).expect("start engine");
        let _ = &mut engine;
        let sys_f32: Vec<f32> = sys_pcm.iter().map(|&s| s as f32 / 32768.0).collect();
        let rec = engine.recognizer_handle();
        let tr = rec
            .transcribe_samples(SAMPLE_RATE as u32, &sys_f32)
            .expect("resident recognizer")
            .expect("asr transcribe_samples");
        eprintln!("E2E PipeWire system.wav ASR => {:?}", tr.text);
        assert!(
            !tr.text.trim().is_empty(),
            "expected non-empty remote call transcript"
        );

        // Verify live PipeWire call auto-detector against a synthetic Zoom stream!
        let dummy_wav = dir.join("zoom_probe.wav");
        let mut zoom = Command::new("pw-record")
            .args([
                "--properties=application.process.binary=zoom application.name=Zoom",
                "--rate=16000",
                "--channels=1",
                "--format=s16",
            ])
            .arg(&dummy_wav)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn synthetic zoom pw-record");
        std::thread::sleep(Duration::from_millis(450));
        let snap = crate::lx::meeting_detect::live_audio_snapshot();
        let detected = crate::lx::meeting_detect::detect_meeting(&snap, None);
        let _ = zoom.kill();
        let _ = zoom.wait();
        eprintln!("E2E PipeWire pactl detected => {:?}", detected);
        assert_eq!(detected.map(|d| d.rule_key), Some("zoom".into()));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
