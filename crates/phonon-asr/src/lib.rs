use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Where a sidecar reader thread nudges its owner after queueing an event, so an event loop can
/// block instead of sleeping between polls. The nudge is an empty line on the owner's command
/// channel, which the engine loop already skips.
#[derive(Clone, Default)]
pub struct Waker(Arc<Mutex<Option<Sender<String>>>>);

impl Waker {
    pub fn set(&self, sender: Sender<String>) {
        if let Ok(mut slot) = self.0.lock() {
            *slot = Some(sender);
        }
    }

    pub fn wake(&self) {
        if let Ok(slot) = self.0.lock() {
            if let Some(sender) = slot.as_ref() {
                let _ = sender.send(String::new());
            }
        }
    }
}

/// Pinned ASR model and runtime. Exact revisions so an upstream release cannot
/// change what shipped users run. The sha256 of every file at this revision is in
/// sidecar/model_pins.json, which the sidecar checks before loading; a test keeps the two in step.
/// The same fine-tuned model and revision as Windows and Linux (phonon-win manifest.rs): the sidecar
/// fetches its int8 ONNX files and loads the MLX-layout copy sidecar/asr_convert.py builds from them.
pub const ASR_MODEL_ID: &str = "Infatoshi/phonon-asr-parakeet-tdt-0.6b-v2-onnx";
pub const ASR_MODEL_REVISION: &str = "76fbda42bfcf7be26cca2488f8fe38ea4328f755";
/// The runtime is the inline dependency of sidecar/asr_server.py, installed from its hashed
/// lock (`sidecar_run_args`); this copy is for display, and a test keeps the three in step.
pub const ASR_RUNTIME_REQUIREMENT: &str = "parakeet-mlx==0.5.2";

/// A local Parakeet folder used instead of the pinned download: the pinned MLX snapshot's layout (config.json,
/// model.safetensors, tokenizer files), e.g. a fine-tuned model with its weights merged in. The sidecar loads it as
/// it is, for MLX and for pa (which reads <dir>/model.safetensors); no revision applies. Unset: the pinned model.
pub const ASR_MODEL_DIR_ENV: &str = "PHONON_ASR_MODEL_DIR";

/// The sidecar's `--model` (and `--revision`, for the pinned hub model only). `model_dir` is the value of
/// PHONON_ASR_MODEL_DIR: empty or unset means the pinned model; anything else must be a folder holding config.json
/// and model.safetensors, or the spawn fails loudly instead of quietly running the stock model.
pub fn asr_model_args(model_dir: Option<&str>) -> Result<Vec<String>> {
    let Some(dir) = model_dir.map(str::trim).filter(|d| !d.is_empty()) else {
        return Ok(vec![
            "--model".into(),
            ASR_MODEL_ID.into(),
            "--revision".into(),
            ASR_MODEL_REVISION.into(),
        ]);
    };
    let path = Path::new(dir);
    for file in ["config.json", "model.safetensors"] {
        if !path.join(file).is_file() {
            bail!("{ASR_MODEL_DIR_ENV}={dir}: no {file} there");
        }
    }
    Ok(vec!["--model".into(), dir.into()])
}

/// Pinned interpreter for both sidecars. Without this, uv falls back to whatever
/// `python3` it finds, which on a Mac with no developer tooling is the system
/// CPython 3.9 that MLX publishes no wheels for. An open-ended range would also
/// drift onto each new release before MLX supports it.
pub const PYTHON_REQUIREMENT: &str = "3.12";

/// The hashed lock of a sidecar script: `<script>.lock` next to it (`uv lock --script`), which
/// pins every package of the script's inline dependencies to one version and the sha256 of
/// each file. `uv run --frozen --script` installs from it alone and refuses a file whose hash
/// differs; it never resolves or rewrites it.
pub fn sidecar_lock(script: &Path) -> std::path::PathBuf {
    let mut name = script.file_name().unwrap_or_default().to_os_string();
    name.push(".lock");
    script.with_file_name(name)
}

/// `uv` arguments that run a sidecar script from its hashed lock, up to and including the
/// script path (its own arguments follow). Fails when the lock is missing: uv would refuse
/// `--frozen` anyway, and the error names the file.
pub fn sidecar_run_args(script: &Path) -> Result<Vec<std::ffi::OsString>> {
    let lock = sidecar_lock(script);
    if !lock.is_file() {
        bail!("missing {}", lock.display());
    }
    let mut args: Vec<std::ffi::OsString> = [
        "run",
        "--frozen",
        "--python",
        PYTHON_REQUIREMENT,
        "--script",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    args.push(script.into());
    Ok(args)
}

/// Last lines a dying sidecar wrote, so its exit can be reported instead of
/// hanging the loader at whatever percentage it reached.
pub struct StderrTail(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

static STDERR_PASS_THROUGH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Copy every sidecar stderr line to this process's stderr (see `StderrTail::capture`).
pub fn pass_stderr_through(on: bool) {
    STDERR_PASS_THROUGH.store(on, std::sync::atomic::Ordering::Relaxed);
}

impl StderrTail {
    const KEEP: usize = 12;

    /// Drains `stderr` on a background thread, keeping only the tail. With
    /// `pass_stderr_through(true)` (the engine's serve mode) every line is also written to this
    /// process's own stderr as `[label] line`, which the bar appends to
    /// ~/Library/Logs/Phonon/engine.log, so a sidecar's last words outlive it.
    pub fn capture(stderr: std::process::ChildStderr, label: &'static str) -> Self {
        let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = std::sync::Arc::clone(&lines);
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                if STDERR_PASS_THROUGH.load(std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("[{label}] {line}");
                }
                let Ok(mut kept) = sink.lock() else { return };
                if kept.len() == Self::KEEP {
                    kept.remove(0);
                }
                kept.push(line);
            }
        });
        Self(lines)
    }

    pub fn text(&self) -> String {
        self.0
            .lock()
            .map(|lines| lines.join("\n"))
            .unwrap_or_default()
    }

    /// Message for a sidecar whose stdout closed before it was ready.
    pub fn exit_message(&self, what: &str) -> String {
        let tail = self.text();
        let tail = tail.trim();
        if tail.is_empty() {
            format!("{what} exited before becoming ready")
        } else {
            format!("{what} exited before becoming ready: {tail}")
        }
    }
}

/// Optional acoustic telemetry emitted on local ASR `result` messages (`asr_server.py`)
/// and forwarded into the correction sidecar's `context`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AsrTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_tokens: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_alternatives: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr_pauses: Option<serde_json::Value>,
}

impl AsrTelemetry {
    pub fn is_empty(&self) -> bool {
        self.asr_tokens.is_none()
            && self.asr_score.is_none()
            && self.asr_alternatives.is_none()
            && self.asr_pauses.is_none()
    }
}

#[derive(Debug, Deserialize)]
struct SidecarMsg {
    #[serde(rename = "type")]
    kind: String,
    pct: Option<f64>,
    msg: Option<String>,
    model: Option<String>,
    text: Option<String>,
    seconds: Option<f64>,
    id: Option<String>,
    #[serde(default)]
    partial: bool,
    index: Option<usize>,
    #[serde(default)]
    asr_tokens: Option<serde_json::Value>,
    #[serde(default)]
    asr_score: Option<f64>,
    #[serde(default)]
    asr_alternatives: Option<serde_json::Value>,
    #[serde(default)]
    asr_pauses: Option<serde_json::Value>,
}

#[derive(Debug, Clone)]
pub enum AsrEvent {
    Status {
        pct: f64,
        msg: String,
    },
    Ready {
        model: String,
        load_ms: f64,
    },
    Result {
        id: Option<String>,
        text: String,
        seconds: f64,
        partial: bool,
        telemetry: Option<AsrTelemetry>,
    },
    /// A speech segment closed by a pause during a segment stream, transcribed on its own.
    Segment {
        id: Option<String>,
        index: usize,
        text: String,
    },
    /// One meeting span transcribed (`transcribe_span`): the sidecar's whole reply
    /// (`sentences`, `quiet`, `audio_seconds`, `seconds`, `model`), passed on as it is.
    Span {
        id: Option<String>,
        body: serde_json::Value,
    },
    Error {
        /// The request the error belongs to, when the sidecar names one.
        id: Option<String>,
        msg: String,
    },
}

pub struct AsrSidecar {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<AsrEvent>,
    waker: Waker,
}

impl AsrSidecar {
    pub fn spawn(root: &Path) -> Result<Self> {
        Self::spawn_with(root, false)
    }

    /// `stream_refine`: segment streaming's ASR side on (SPEC "Streaming refine"); the
    /// sidecar reads it from PHONON_STREAM_REFINE.
    pub fn spawn_with(root: &Path, stream_refine: bool) -> Result<Self> {
        let script = root.join("sidecar/asr_server.py");
        if !script.is_file() {
            bail!("missing {}", script.display());
        }
        let uv = resolve_uv().context("uv not found; install it with Homebrew")?;
        let model_args = asr_model_args(std::env::var(ASR_MODEL_DIR_ENV).ok().as_deref())?;
        let started = Instant::now();
        let mut command = Command::new(&uv);
        command
            .args(sidecar_run_args(&script)?)
            .args(&model_args)
            .env(
                "PHONON_STREAM_REFINE",
                if stream_refine { "1" } else { "0" },
            )
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        apply_offline_policy(&mut command, &uv, &script);
        let mut child = command.spawn().context("spawn ASR")?;
        let stdout = child.stdout.take().context("asr stdout")?;
        let stdin = child.stdin.take().context("asr stdin")?;
        let stderr = StderrTail::capture(child.stderr.take().context("asr stderr")?, "asr");
        let (tx, rx) = mpsc::channel();
        let waker = Waker::default();
        let thread_waker = waker.clone();
        thread::spawn(move || {
            let mut ready = false;
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let Ok(msg) = serde_json::from_str::<SidecarMsg>(&line) else {
                    continue;
                };
                let event = match msg.kind.as_str() {
                    "status" => AsrEvent::Status {
                        pct: msg.pct.unwrap_or(0.0),
                        msg: msg.msg.unwrap_or_default(),
                    },
                    "ready" => {
                        ready = true;
                        AsrEvent::Ready {
                            model: msg.model.unwrap_or_else(|| "parakeet".into()),
                            load_ms: started.elapsed().as_secs_f64() * 1000.0,
                        }
                    }
                    "result" => {
                        let t = AsrTelemetry {
                            asr_tokens: msg.asr_tokens,
                            asr_score: msg.asr_score,
                            asr_alternatives: msg.asr_alternatives,
                            asr_pauses: msg.asr_pauses,
                        };
                        AsrEvent::Result {
                            id: msg.id,
                            text: msg.text.unwrap_or_default(),
                            seconds: msg.seconds.unwrap_or(0.0),
                            partial: msg.partial,
                            telemetry: (!t.is_empty()).then_some(t),
                        }
                    }
                    "span" => AsrEvent::Span {
                        id: msg.id,
                        body: serde_json::from_str(&line).unwrap_or_default(),
                    },
                    "segment" => AsrEvent::Segment {
                        id: msg.id,
                        index: msg.index.unwrap_or(0),
                        text: msg.text.unwrap_or_default(),
                    },
                    "error" => AsrEvent::Error {
                        id: msg.id,
                        msg: msg.msg.unwrap_or_else(|| "asr error".into()),
                    },
                    _ => continue,
                };
                if tx.send(event).is_err() {
                    return;
                }
                thread_waker.wake();
            }
            // stdout closed. If that happened before `ready`, the process died
            // during startup and nobody would ever hear about it otherwise.
            if !ready {
                let _ = tx.send(AsrEvent::Error {
                    id: None,
                    msg: stderr.exit_message("ASR sidecar"),
                });
                thread_waker.wake();
            }
        });
        Ok(Self {
            child,
            stdin,
            rx,
            waker,
        })
    }

    /// Nudge `sender` (an empty line) whenever an event is queued.
    pub fn set_waker(&self, sender: Sender<String>) {
        self.waker.set(sender);
    }

    pub fn poll(&self) -> Vec<AsrEvent> {
        let mut events = Vec::new();
        while let Ok(event) = self.rx.try_recv() {
            events.push(event);
        }
        events
    }

    pub fn send(&mut self, value: serde_json::Value) -> Result<()> {
        writeln!(self.stdin, "{value}")?;
        self.stdin.flush()?;
        Ok(())
    }

    /// Dictionary terms for the recognizer to favor (Metal Parakeet's in-decode boosting).
    /// Replaces the previous list; an empty list turns boosting off.
    pub fn set_terms(&mut self, terms: &[String]) -> Result<()> {
        self.send(json!({"cmd":"terms", "terms":terms}))
    }

    /// `set_terms` with what each term may sound like:
    /// `{"cmd":"terms","terms":[..],"entries":[{"term":..,"spoken_forms":[..]}]}`. Any
    /// serializable entry works (phonon-core's `AsrTermEntry`); this crate does not depend
    /// on phonon-core. A sidecar that knows only `terms` ignores `entries`.
    pub fn set_term_entries<E: Serialize>(
        &mut self,
        terms: &[String],
        entries: &[E],
    ) -> Result<()> {
        self.send(term_entries_command(terms, entries)?)
    }

    /// Unfamiliar terms read off the screen for the dictation under way, favored beside the
    /// dictionary's; replaces the previous list, and an empty list clears it.
    pub fn set_screen_terms(&mut self, terms: &[String]) -> Result<()> {
        self.send(screen_terms_command(terms))
    }

    pub fn transcribe(&mut self, path: &Path, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"transcribe", "path":path, "id":id}))
    }

    /// One bounded span of one meeting track: `chunks` ([{"path","start_sample"}]) cover
    /// track samples [start_sample, end_sample); the reply is AsrEvent::Span.
    pub fn transcribe_span(
        &mut self,
        id: &str,
        chunks: &serde_json::Value,
        start_sample: i64,
        end_sample: i64,
    ) -> Result<()> {
        self.send(json!({
            "cmd": "transcribe_span",
            "id": id,
            "chunks": chunks,
            "start_sample": start_sample,
            "end_sample": end_sample,
        }))
    }

    pub fn stream_start(&mut self, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"stream_start", "id":id}))
    }

    pub fn stream_chunk(&mut self, pcm16: &str, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"stream_chunk", "pcm16":pcm16, "id":id}))
    }

    pub fn stream_stop(&mut self, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"stream_stop", "id":id}))
    }

    /// Abandon an open stream (preview or segment) without emitting a transcript,
    /// releasing its audio buffers so idle trimming can reclaim memory.
    pub fn stream_abandon(&mut self, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"stream_abandon", "id":id}))
    }

    /// Start a segment stream: chunks are cut at pauses and each closed segment is
    /// transcribed while the speaker keeps talking (AsrEvent::Segment).
    pub fn stream_start_segments(&mut self, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"stream_start", "id":id, "segments": true}))
    }

    /// Finish a segment stream at key release: the sidecar appends the part of `path` it has
    /// not received (none when `path` is None: the stream holds all the audio), transcribes
    /// the open segment, and answers with the whole transcript as a final AsrEvent::Result.
    pub fn stream_finish(&mut self, path: Option<&Path>, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"stream_finish", "path":path, "id":id}))
    }

    pub fn warmup_stream(&mut self, path: &Path, id: Option<&str>) -> Result<()> {
        self.send(json!({"cmd":"warmup_stream", "path":path, "id":id}))
    }

    /// Release idle caches in the ASR sidecar and Metal helper without unloading weights.
    pub fn trim(&mut self) -> Result<()> {
        self.send(trim_command())
    }

    /// Wake idle Metal ASR buffers on key-down while the user starts speaking.
    pub fn prewarm(&mut self) -> Result<()> {
        self.send(json!({"cmd": "prewarm"}))
    }

    pub fn send_shutdown(&mut self) {
        let _ = self.send(json!({"cmd":"shutdown"}));
    }

    pub fn wait_shutdown_until(&mut self, deadline: Instant) {
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    pub fn shutdown(&mut self) {
        self.send_shutdown();
        self.wait_shutdown_until(Instant::now() + Duration::from_millis(300));
    }
}

fn trim_command() -> serde_json::Value {
    json!({"cmd": "trim"})
}

fn term_entries_command<E: Serialize>(
    terms: &[String],
    entries: &[E],
) -> Result<serde_json::Value> {
    Ok(json!({
        "cmd": "terms",
        "terms": terms,
        "entries": serde_json::to_value(entries).context("serialize ASR term entries")?,
    }))
}

fn screen_terms_command(terms: &[String]) -> serde_json::Value {
    json!({"cmd": "screen_terms", "terms": terms})
}

pub fn resolve_uv() -> Option<std::path::PathBuf> {
    let bundled = std::env::current_exe().ok().and_then(|executable| {
        executable
            .parent()
            .map(|directory| directory.join("uv"))
            .filter(|path| path.is_file())
    });
    bundled.or_else(|| which::which("uv").ok()).or_else(|| {
        ["/opt/homebrew/bin/uv", "/usr/local/bin/uv"]
            .into_iter()
            .map(std::path::PathBuf::from)
            .find(|path| path.is_file())
    })
}

/// True when uv can assemble the environment of the sidecar `script` from its
/// lock and its cache alone. Without this, a launch with no network can wait on
/// uv's retries (about 33 s) even though every wheel is already on disk.
pub fn uv_offline_ready(uv: &Path, script: &Path) -> bool {
    if !sidecar_lock(script).is_file() {
        return false;
    }
    Command::new(uv)
        .args([
            "sync",
            "--offline",
            "--frozen",
            "--quiet",
            "--python",
            PYTHON_REQUIREMENT,
            "--script",
        ])
        .arg(script)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

/// Pin a sidecar launch to uv's cache when the cache is enough, so a Mac with
/// no network or a captive portal starts dictation instead of waiting on
/// PyPI. A first launch with nothing cached still resolves online.
pub fn apply_offline_policy(command: &mut Command, uv: &Path, script: &Path) {
    if uv_offline_ready(uv, script) {
        command.env("UV_OFFLINE", "1");
    }
}

impl Drop for AsrSidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        asr_model_args, screen_terms_command, sidecar_lock, sidecar_run_args, term_entries_command,
        Waker, ASR_MODEL_ID, ASR_MODEL_REVISION,
    };
    use std::sync::mpsc;

    #[test]
    fn term_and_screen_term_commands_match_the_sidecar_wire() {
        #[derive(serde::Serialize)]
        struct Entry {
            term: &'static str,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            spoken_forms: Vec<&'static str>,
        }
        let command = term_entries_command(
            &["cuBLAS".to_string(), "CUDA".to_string()],
            &[
                Entry {
                    term: "cuBLAS",
                    spoken_forms: vec!["koo bloss"],
                },
                Entry {
                    term: "CUDA",
                    spoken_forms: vec![],
                },
            ],
        )
        .unwrap();
        assert_eq!(
            command,
            serde_json::json!({
                "cmd": "terms",
                "terms": ["cuBLAS", "CUDA"],
                "entries": [{"term":"cuBLAS","spoken_forms":["koo bloss"]},{"term":"CUDA"}],
            })
        );
        assert_eq!(
            screen_terms_command(&["H100".to_string()]),
            serde_json::json!({"cmd":"screen_terms","terms":["H100"]})
        );
        assert_eq!(
            screen_terms_command(&[]),
            serde_json::json!({"cmd":"screen_terms","terms":[]})
        );
        assert_eq!(super::trim_command(), serde_json::json!({"cmd": "trim"}));
    }

    /// sidecar/model_pins.json holds the hashes the sidecar checks; it must pin the same commit.
    #[test]
    fn the_sidecar_pin_file_agrees_with_the_pinned_revision() {
        let pins: serde_json::Value =
            serde_json::from_str(include_str!("../../../sidecar/model_pins.json")).unwrap();
        assert_eq!(pins["models"][ASR_MODEL_ID]["revision"], ASR_MODEL_REVISION);
        assert!(
            pins["models"][ASR_MODEL_ID]["files"]["encoder.int8.onnx.data"]["sha256"].is_string()
        );
        assert!(
            pins["models"][ASR_MODEL_ID]["converted"]["model.safetensors"]["sha256"].is_string()
        );
    }

    /// The Mac runs the same speech model revision as Windows and Linux (GOAL R25).
    #[test]
    fn the_mac_speech_model_is_the_windows_and_linux_one() {
        let manifest = include_str!("../../phonon-win/src/manifest.rs");
        assert!(manifest.contains(&format!(
            "pub const ASR_MODEL_ID: &str = \"{ASR_MODEL_ID}\";"
        )));
        assert!(manifest.contains(&format!(
            "pub const ASR_MODEL_REVISION: &str = \"{ASR_MODEL_REVISION}\";"
        )));
    }

    #[test]
    fn asr_model_args_pin_the_hub_model_without_an_override() {
        let pinned = vec!["--model", ASR_MODEL_ID, "--revision", ASR_MODEL_REVISION];
        assert_eq!(asr_model_args(None).unwrap(), pinned);
        assert_eq!(asr_model_args(Some("")).unwrap(), pinned);
        assert_eq!(asr_model_args(Some("  ")).unwrap(), pinned);
    }

    #[test]
    fn asr_model_args_pass_a_model_folder_without_a_revision() {
        let dir = std::env::temp_dir().join(format!("phonon-asr-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.to_str().unwrap().to_string();

        // incomplete folders fail instead of silently running the stock model
        let err = asr_model_args(Some(&path)).unwrap_err().to_string();
        assert!(err.contains("config.json"), "{err}");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        let err = asr_model_args(Some(&path)).unwrap_err().to_string();
        assert!(err.contains("model.safetensors"), "{err}");

        std::fs::write(dir.join("model.safetensors"), b"").unwrap();
        assert_eq!(
            asr_model_args(Some(&path)).unwrap(),
            vec!["--model", path.as_str()]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sidecars_run_frozen_from_their_lock_and_refuse_without_one() {
        let dir = std::env::temp_dir().join(format!("phonon-asr-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("asr_server.py");
        std::fs::write(&script, "").unwrap();
        let err = sidecar_run_args(&script).unwrap_err().to_string();
        assert!(err.contains("asr_server.py.lock"), "{err}");

        std::fs::write(sidecar_lock(&script), "").unwrap();
        let args = sidecar_run_args(&script).unwrap();
        let args: Vec<&str> = args.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(
            args,
            [
                "run",
                "--frozen",
                "--python",
                "3.12",
                "--script",
                script.to_str().unwrap()
            ]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The shipped sidecars carry their locks next to them.
    #[test]
    fn both_sidecar_locks_exist() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sidecar");
        for script in ["asr_server.py", "polish_server.py"] {
            assert!(sidecar_lock(&root.join(script)).is_file(), "{script}.lock");
        }
    }

    #[test]
    fn asr_model_args_reject_a_missing_folder() {
        assert!(asr_model_args(Some("/nonexistent/phonon-asr-model")).is_err());
    }

    #[test]
    fn waker_nudges_with_an_empty_line_once_set() {
        let waker = Waker::default();
        waker.wake(); // nothing set yet: no panic, nothing sent
        let (tx, rx) = mpsc::channel();
        waker.clone().set(tx);
        waker.wake();
        assert_eq!(rx.try_recv().as_deref(), Ok(""));
        assert!(rx.try_recv().is_err());
    }
}
