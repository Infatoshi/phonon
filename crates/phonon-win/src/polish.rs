//! Transcript correction through llama.cpp, with Phonon's public refiner.
//!
//! The refiner (fine-tuned LFM3-1.7B, Q4_K_S GGUF) is the model the iPhone and
//! Android builds run, and the one macOS falls back to. Windows and Linux run it
//! inside a resident `llama-server`, with the prompt built exactly as
//! `ios/App/Refiner.swift` and `android/.../refiner_jni.cpp` build it: the refiner
//! system prompt plus the writing-mode line, the bare transcript as the user
//! turn, the chat template with thinking closed, greedy decoding without a
//! repetition penalty, at most 1.5 x the transcript's tokens + 32, and the
//! length guard that keeps the raw transcript when the answer runs away.
//!
//! Correction is mandatory. A recogniser result that never reaches this stage is
//! a failure, not a degraded mode.

#[cfg(not(target_os = "linux"))]
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};

use crate::fetch;
use crate::http;
use crate::manifest;

/// The refiner's prompt is defined once for Rust (`phonon_llm::refiner_prompt`, checked
/// against the training-side builders' output in fixtures/refiner_prompt_cases.json).
#[cfg(test)]
pub use phonon_llm::refiner_prompt::mode_line;
pub use phonon_llm::refiner_prompt::MODES;

/// The mode a dictation uses until the user picks another from the tray
/// (`crate::mode`), and the one the startup check, the warm-up and the speed probe
/// always use. Nothing tells Windows and Linux yet which app has focus.
pub const DEFAULT_MODE: &str = "minimal";

/// The model may take this long to load before the server is called dead.
const READY_TIMEOUT: Duration = Duration::from_secs(600);

/// Every GPU try of one runtime together (listing, start, warm-up, speed probe)
/// gets this long; then the next path in the fallback order starts. A GPU server
/// on a 3090 is ready in a few seconds; a hung driver must not hold up the CPU
/// fallback for `READY_TIMEOUT`.
const GPU_BUDGET: Duration = Duration::from_secs(120);

/// One GPU listing, warm-up or speed probe request may take at most this long.
const GPU_STEP: Duration = Duration::from_secs(30);

/// The warm-up and the corrections themselves (CPU or a GPU that passed its
/// checks) may take this long.
const CORRECTION_TIMEOUT: Duration = Duration::from_secs(300);

/// One correction request on a GPU that passed its checks may take this long;
/// past it the GPU server counts as hung and correction moves to the CPU. The
/// largest request is one sentence group: about 330 transcript tokens of prompt
/// and at most 1.5 x 330 + 32 = 527 generated tokens. At the `MIN_GPU_DECODE`
/// floor of 60 tokens/s that is under 9 s of decoding plus well under 2 s of GPU
/// prefill, so 60 s leaves more than 5x headroom for a GPU that slowed down (a
/// game sharing it) before calling it hung. The CPU keeps `CORRECTION_TIMEOUT`:
/// a slow CPU at 4 tokens/s needs over two minutes for the same request.
const GPU_CORRECTION_TIMEOUT: Duration = Duration::from_secs(60);

/// What is left of `deadline`, at most `cap`.
fn left(deadline: Instant, cap: Duration) -> Duration {
    deadline.saturating_duration_since(Instant::now()).min(cap)
}

/// The whole prompt for one transcript, as the iPhone builds it.
pub fn prompt(raw: &str, mode: &str) -> String {
    prompt_with(raw, mode, &[])
}

/// The prompt with the personal dictionary's vocabulary line after the mode line
/// (no line for an empty vocabulary). Windows and Linux have no screen text and no
/// text before the cursor, so the refiner's On-screen and Before-cursor lines are
/// left out, as in its training rows without them.
pub fn prompt_with(raw: &str, mode: &str, vocabulary: &[String]) -> String {
    phonon_llm::refiner_prompt::prompt(raw, mode, vocabulary, None, None)
}

/// How many tokens the refiner may generate: 1.5 x the transcript's + 32.
pub fn output_budget(raw_tokens: u32) -> u32 {
    (1.5 * raw_tokens as f64) as u32 + 32
}

/// Strip accidental wrapper quotes or prompt prefixes and apply the runaway length guard.
pub fn guarded(raw: &str, answer: &str) -> (String, bool) {
    let raw_trimmed = raw.trim();
    let mut cleaned = answer.trim();
    for prefix in [
        "Corrected:",
        "Corrected transcript:",
        "Output:",
        "Transcript:",
    ] {
        if let Some(rest) = cleaned.strip_prefix(prefix) {
            cleaned = rest.trim();
        }
    }
    if !(raw_trimmed.starts_with('"') && raw_trimmed.ends_with('"'))
        && cleaned.len() >= 2
        && cleaned.starts_with('"')
        && cleaned.ends_with('"')
    {
        cleaned = cleaned[1..cleaned.len() - 1].trim();
    }
    let raw_words = raw_trimmed.split_whitespace().count() as f64;
    let fired =
        cleaned.is_empty() || cleaned.split_whitespace().count() as f64 > 1.2 * raw_words + 20.0;
    if fired {
        (raw_trimmed.to_string(), true)
    } else {
        (cleaned.to_string(), false)
    }
}

/// How many threads llama.cpp should use: about one per physical core, never
/// every logical CPU. Decoding is memory-bound, and ggml's threads wait on each
/// other every layer, so one thread that the scheduler parks (an SMT sibling, a
/// browser, a VM) stalls them all. On a 16-core 9950X3D with another 8-thread
/// load running, 31 threads decoded 4.9-21.8 tokens/s and 16 or 8 threads
/// 35-37 (DEVLOG 2026-11-05). Small machines keep one CPU free for the tray,
/// the hook, and whatever the user is typing into.
pub fn thread_count(logical_cpus: usize) -> usize {
    if logical_cpus <= 4 {
        return logical_cpus.saturating_sub(1).max(1);
    }
    (logical_cpus / 2).min(16)
}

/// A free loopback port. The server binds it a moment later; nothing else on the
/// machine is looking for a port in that instant.
fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").context("reserve a local port")?;
    Ok(listener.local_addr()?.port())
}

/// The generated text in one `/completion` reply.
pub fn parse_reply(value: &serde_json::Value) -> Result<String> {
    value
        .get("content")
        .and_then(|c| c.as_str())
        .map(str::to_string)
        .ok_or_else(|| anyhow!("correction reply has no content ({})", fields(value)))
}

/// A reply's field names, for an error: the reply itself can echo the prompt,
/// which holds the dictation, and these errors reach stderr (the journal on Linux).
fn fields(value: &serde_json::Value) -> String {
    match value.as_object() {
        Some(object) => object.keys().cloned().collect::<Vec<_>>().join(", "),
        None => "not an object".into(),
    }
}

/// The compute path the correction server runs on.
#[derive(Debug, Clone, PartialEq)]
pub enum ComputePath {
    /// A tuned CUDA runtime from the backend manifest, every layer offloaded:
    /// the build's directory name and the card's name.
    TunedCuda { build: String, device: String },
    /// The bundled runtime's Vulkan backend, every layer offloaded: the device's
    /// name as llama.cpp lists it, and its measured decode speed.
    Vulkan { device: String, tokens_per_s: f64 },
    /// llama.cpp's CPU backend; no layer or op leaves the CPU. `reason` says why
    /// no GPU path is in use.
    Cpu { reason: String },
}

impl ComputePath {
    /// The path's short name, as reasons and the log use it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::TunedCuda { .. } => TUNED_CUDA,
            Self::Vulkan { .. } => VULKAN,
            Self::Cpu { .. } => "CPU",
        }
    }
}

const TUNED_CUDA: &str = "tuned CUDA";
const VULKAN: &str = "Vulkan";

/// A path the start passed over before the one in use, and why.
#[derive(Debug, Clone, PartialEq)]
pub struct Skipped {
    pub path: &'static str,
    pub reason: String,
}

/// Where correction runs, and why each earlier path in the fallback order is not
/// in use.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub path: ComputePath,
    pub skipped: Vec<Skipped>,
}

impl Route {
    pub fn on_gpu(&self) -> bool {
        !matches!(self.path, ComputePath::Cpu { .. })
    }

    /// Where correction runs, in words: "the CPU (Vulkan: no NVIDIA, AMD or Intel
    /// GPU)". A CPU route's reason already covers what was passed over; a GPU route
    /// lists it after the device.
    pub fn describe(&self) -> String {
        let place = match &self.path {
            ComputePath::TunedCuda { build, device } => {
                format!("{device} with the tuned CUDA build {build}")
            }
            ComputePath::Vulkan {
                device,
                tokens_per_s,
            } => format!("{device} through Vulkan ({tokens_per_s:.0} tokens/s)"),
            ComputePath::Cpu { reason } => return format!("the CPU ({reason})"),
        };
        if self.skipped.is_empty() {
            place
        } else {
            format!("{place}; passed over {}", reasons(&self.skipped))
        }
    }

    /// The status line the settings window and `info` show (`engine-status.txt`).
    pub fn status(&self) -> String {
        format!(
            "Speech recognition on the CPU, correction on {}",
            self.describe()
        )
    }
}

/// "tuned CUDA: none in this release; Vulkan: no NVIDIA, AMD or Intel GPU".
fn reasons(skipped: &[Skipped]) -> String {
    skipped
        .iter()
        .map(|skip| format!("{}: {}", skip.path, skip.reason))
        .collect::<Vec<_>>()
        .join("; ")
}

/// settings.json `compute`: which paths the start may try. `Auto` is the
/// fallback order (tuned CUDA, Vulkan, CPU); the others force one path, and a
/// forced GPU path that fails still ends on the CPU with the reason recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compute {
    Auto,
    Cpu,
    Vulkan,
    Cuda,
}

impl Compute {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Vulkan => "vulkan",
            Self::Cuda => "cuda",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "vulkan" => Some(Self::Vulkan),
            "cuda" => Some(Self::Cuda),
            _ => None,
        }
    }
}

/// A CPU at or above this busy fraction is "saturated": ggml's threads meet at a
/// barrier on every graph node, and on Windows a preempted thread stalls the rest
/// for a scheduler quantum. Bare-metal 9950X3D with a busy loop on every CPU:
/// 8 threads 0.6-2.3 t/s prefill and no 32-token decode within 120 s, 1 thread
/// 29 / 5.7 t/s; QA VM (8 vCPU): 4 threads 21.9 / 1.7, 1 thread 96.6 / 12.7
/// (DEVLOG 2026-11-07 9:50 pm and 10:30 pm).
pub const SATURATED: f64 = 0.85;

/// Threads of the fallback corrector used while the CPU is saturated. Windows 11
/// VM, 8 vCPU, a Normal-priority busy loop on every vCPU, llama-bench pp16+tg32 at
/// AboveNormal, two rounds (2026-11-10): 1 thread 16.0 / 15.6 t/s, 2 threads
/// 17.2 / 17.1, 3 threads 16.7 / 3.5 (one round stalled). Two looked stable on
/// that one VM, but bare metal was never measured, so it stays at one until a
/// bare-metal comparison.
const LEAN_THREADS: usize = 1;

/// Threads of the fallback corrector on a machine with `logical_cpus` logical
/// CPUs: `LEAN_THREADS`, never more than the main server gets.
fn lean_threads(logical_cpus: usize) -> usize {
    LEAN_THREADS.min(thread_count(logical_cpus))
}

/// PCI vendor ids of GPU makers that ship a Vulkan driver on Windows and Linux:
/// NVIDIA, AMD, Intel. A machine with none of them (a VM's virtual adapter,
/// Microsoft Basic Display) has no device `--list-devices` could offer, and the
/// listing is not free: cold, with real-time scanning on and every vCPU busy, it
/// hit its 20 s timeout (W11, Windows 11 VM, 2026-11-10). Integrated GPUs keep the
/// listing: registry memory sizes cannot tell them from discrete ones (DEVLOG
/// 2026-11-07), and `MIN_GPU_DECODE` still decides.
const GPU_VENDORS: &[&str] = &["VEN_10DE", "VEN_1002", "VEN_8086"];

/// Whether any DRM card under `drm` (Linux: /sys/class/drm) is from a GPU vendor:
/// `card0/device/vendor` holds the PCI vendor id as "0x10de". Connector entries
/// (`card0-HDMI-A-1`) and render nodes carry no vendor file of their own or
/// repeat their card's; an unreadable or missing directory means no GPU.
#[cfg(any(target_os = "linux", test))]
fn linux_gpu_vendor_in(drm: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(drm) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry.file_name().to_string_lossy().starts_with("card")
            && std::fs::read_to_string(entry.path().join("device").join("vendor")).is_ok_and(
                |vendor| {
                    let vendor = vendor.trim().to_ascii_lowercase();
                    vendor.strip_prefix("0x").is_some_and(|hex| {
                        GPU_VENDORS
                            .iter()
                            .any(|known| known[4..].eq_ignore_ascii_case(hex))
                    })
                },
            )
    })
}

/// Whether this machine has an NVIDIA, AMD or Intel display adapter, the only
/// ones worth asking llama.cpp to list Vulkan devices for.
#[cfg(windows)]
fn gpu_vendor_present() -> bool {
    any_gpu_vendor(&display_adapter_ids())
}

#[cfg(target_os = "linux")]
fn gpu_vendor_present() -> bool {
    linux_gpu_vendor_in(Path::new("/sys/class/drm"))
}

/// macOS runs this crate's tests only; its app corrects through the Mac engine.
#[cfg(not(any(windows, target_os = "linux")))]
fn gpu_vendor_present() -> bool {
    false
}

/// Whether any display adapter id ("PCI\VEN_10DE&DEV_2204&...") is from a GPU vendor.
#[cfg(any(windows, test))]
fn any_gpu_vendor(adapter_ids: &[String]) -> bool {
    adapter_ids.iter().any(|id| {
        let id = id.to_ascii_uppercase();
        id.strip_prefix("PCI\\")
            .is_some_and(|rest| GPU_VENDORS.iter().any(|vendor| rest.starts_with(vendor)))
    })
}

/// The PnP ids of the display adapters Windows knows (EnumDisplayDevicesW).
#[cfg(windows)]
pub fn display_adapter_ids() -> Vec<String> {
    use windows_sys::Win32::Graphics::Gdi::{EnumDisplayDevicesW, DISPLAY_DEVICEW};
    let mut ids = Vec::new();
    for index in 0..32 {
        // SAFETY: a zeroed DISPLAY_DEVICEW with `cb` set is what the call expects.
        let mut device: DISPLAY_DEVICEW = unsafe { std::mem::zeroed() };
        device.cb = std::mem::size_of::<DISPLAY_DEVICEW>() as u32;
        if unsafe { EnumDisplayDevicesW(std::ptr::null(), index, &mut device, 0) } == 0 {
            break;
        }
        let end = device.DeviceID.iter().position(|&c| c == 0).unwrap_or(128);
        ids.push(String::from_utf16_lossy(&device.DeviceID[..end]));
    }
    ids
}

/// The `VulkanN` device to offload to: the first one `llama-server --list-devices`
/// prints ("  Vulkan0: NVIDIA GeForce RTX 3090 (24322 MiB, 23554 MiB free)").
/// llama.cpp leaves integrated GPUs out of that list when a discrete one exists
/// (an RTX 3090 + Ryzen 9950X3D desktop lists the 3090, not the Radeon iGPU); an iGPU-only
/// machine lists its iGPU, and `MIN_GPU_DECODE` decides whether it is worth using.
/// `kind` is the device prefix: "Vulkan", or "CUDA" for a tuned CUDA runtime
/// ("  CUDA0: NVIDIA GeForce RTX 3090 (24135 MiB, 23700 MiB free)").
pub fn pick_device(listing: &str, kind: &str) -> Option<String> {
    listing.lines().find_map(|line| {
        let (device, _) = line.trim().split_once(':')?;
        let index = device.strip_prefix(kind)?;
        index.parse::<u32>().ok()?;
        Some(device.to_string())
    })
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VulkanDevice {
    pub id: String,
    pub name: String,
}

fn vulkan_devices(listing: &str) -> Vec<VulkanDevice> {
    listing
        .lines()
        .filter_map(|line| {
            let (id, _) = line.trim().split_once(':')?;
            id.strip_prefix("Vulkan")?.parse::<u32>().ok()?;
            Some(VulkanDevice {
                id: id.into(),
                name: device_name(listing, id)?,
            })
        })
        .collect()
}

pub fn resolve_vulkan_device<'a>(
    devices: &'a [VulkanDevice],
    selected: &VulkanDevice,
) -> Result<&'a VulkanDevice> {
    let matches: Vec<_> = devices
        .iter()
        .filter(|device| device.name == selected.name)
        .collect();
    match matches.as_slice() {
        [device] => Ok(*device),
        [] => bail!("selected Vulkan GPU {} is unavailable", selected.name),
        // Identical GPU names use enumeration IDs; use UUIDs if the runtime exposes them.
        same_name => same_name
            .iter()
            .copied()
            .find(|device| device.id == selected.id)
            .ok_or_else(|| anyhow!("selected Vulkan GPU {} is ambiguous", selected.name)),
    }
}

fn selected_vulkan_device(listing: &str, selected: &VulkanDevice) -> Result<String> {
    let devices = vulkan_devices(listing);
    Ok(resolve_vulkan_device(&devices, selected)?.id.clone())
}

/// Query the installed correction runtime without loading a model.
pub fn available_vulkan_devices() -> Result<Vec<VulkanDevice>> {
    if !gpu_vendor_present() {
        return Ok(Vec::new());
    }
    let server = fetch::sentinel_path(&manifest::LLAMA_RUNTIME);
    if !server.is_file() {
        bail!("Correction runtime is not installed. Start Phonon to download it first.");
    }
    let workdir = server.parent().unwrap_or(Path::new("."));
    let listing = device_listing(&server, &[], workdir, GPU_STEP)
        .ok_or_else(|| anyhow!("Could not list Vulkan GPUs. Check the driver and try again."))?;
    Ok(vulkan_devices(&listing))
}

/// The name the listing gives device `id` ("Vulkan0" in "  Vulkan0: NVIDIA
/// GeForce RTX 3090 (24322 MiB, 23554 MiB free)" is "NVIDIA GeForce RTX 3090").
fn device_name(listing: &str, id: &str) -> Option<String> {
    listing.lines().find_map(|line| {
        let (device, rest) = line.trim().split_once(':')?;
        if device != id {
            return None;
        }
        let name = rest.split(" (").next().unwrap_or(rest).trim();
        (!name.is_empty()).then(|| name.to_string())
    })
}

/// A GPU that decodes slower than this stays unused: a CPU gives the refiner 15-57
/// tokens/s (laptop 4-core to 9950X3D), and an integrated GPU sharing the CPU's
/// memory was not measured. The 3090 on Vulkan decodes about 400 (b12132, 2026-11-07).
const MIN_GPU_DECODE: f64 = 60.0;

/// Decode speed of the server at `base`, from llama-server's own timings for a
/// 32-token greedy completion.
fn decode_rate(base: &str, timeout: Duration) -> Option<f64> {
    if timeout.is_zero() {
        return None;
    }
    let tokens = tokenize(
        base,
        &prompt(
            "one two three four five six seven eight nine ten",
            DEFAULT_MODE,
        ),
    )
    .ok()?;
    let value: serde_json::Value = http::agent()
        .post(&format!("{base}/completion"))
        .timeout(timeout)
        .send_json(serde_json::json!({
            "prompt": tokens, "n_predict": 32, "temperature": 0.0, "top_k": 1,
            "cache_prompt": false, "stream": false,
        }))
        .ok()?
        .into_json()
        .ok()?;
    value.get("timings")?.get("predicted_per_second")?.as_f64()
}

/// One running `llama-server`.
pub struct Server {
    /// None only for the stand-ins the start tests use (no process at all).
    child: Option<Child>,
    base: String,
    /// The kill-on-close job that holds the server (Windows), kept open for the
    /// life of the process.
    #[cfg(windows)]
    job: isize,
}

impl Server {
    /// How the server's process ended, if it has.
    fn exited(&mut self) -> Option<std::process::ExitStatus> {
        self.child.as_mut()?.try_wait().ok().flatten()
    }

    /// A server already running as `child` at `base` (a test's fake server).
    #[cfg(test)]
    fn from_child(child: Option<Child>, base: &str) -> Self {
        Self {
            child,
            base: base.to_string(),
            #[cfg(windows)]
            job: 0,
        }
    }
}

/// Put the server in a job that Windows kills when its last handle closes. Phonon
/// holds that handle until it exits, so a crash or an End Task from Task Manager
/// takes the server (about 1 GB) with it instead of leaving it running.
#[cfg(windows)]
fn kill_with_parent(child: &Child) -> isize {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            eprintln!("phonon: CreateJobObjectW failed; the correction server may outlive a crash");
            return 0;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if set == 0 || AssignProcessToJobObject(job, child.as_raw_handle() as _) == 0 {
            eprintln!("phonon: could not tie the correction server to Phonon's lifetime");
        }
        job as isize
    }
}

/// The server executable and the model file, checked to exist.
fn runtime_files() -> Result<(PathBuf, PathBuf)> {
    let server = fetch::sentinel_path(&manifest::LLAMA_RUNTIME);
    if !server.is_file() {
        bail!(
            "{} is missing; run the first-run download",
            server.display()
        );
    }
    let model: PathBuf = fetch::component_dir(&manifest::POLISH_MODEL).join(manifest::POLISH_GGUF);
    if !model.is_file() {
        bail!("{} is missing", model.display());
    }
    Ok((server, model))
}

/// A command for the bundled server that shows no console window (Windows) and
/// finds its shared libraries (Linux). `env` is set on the child only (a tuned
/// runtime pins its device with CUDA_VISIBLE_DEVICES). `workdir` is the CPU
/// runtime's directory for every server: ggml loads its backends from the
/// executable's directory and the working directory, so a tuned CUDA-only
/// runtime (no libggml-cpu-*.so of its own, which keeps its download near 15 MB)
/// takes its CPU variant from the CPU runtime every install already has.
fn server_command(server: &Path, env: &[(String, String)], workdir: &Path) -> Result<Command> {
    let mut command = Command::new(server);
    command.stdin(Stdio::null());
    command.envs(env.iter().map(|(k, v)| (k, v)));
    command.current_dir(workdir);
    #[cfg(windows)]
    {
        // Without CREATE_NO_WINDOW the server owns a console window that sits on
        // the desktop for the life of the tray app. Above normal like Phonon itself
        // (win/mod.rs); a child does not inherit that class.
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::ABOVE_NORMAL_PRIORITY_CLASS;
        command.creation_flags(crate::asr::CREATE_NO_WINDOW | ABOVE_NORMAL_PRIORITY_CLASS);
    }
    // every runtime (the CPU one, a tuned GPU one) keeps its libraries beside its server
    #[cfg(target_os = "linux")]
    if let Some(dir) = server.parent() {
        crate::linux::runtime_libraries(&mut command, dir)?;
    }
    Ok(command)
}

/// What the server prints for `--list-devices` (stdout and stderr, which carries
/// ggml's per-device lines). A machine without the driver lists no device; a
/// module that fails to load (wrong driver, missing library) lists none either.
fn device_listing(
    server: &Path,
    env: &[(String, String)],
    workdir: &Path,
    timeout: Duration,
) -> Option<String> {
    let mut command = server_command(server, env, workdir).ok()?;
    command
        .arg("--list-devices")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().ok()?;
    let started = Instant::now();
    // A driver can take seconds to initialise; a hung one must not hold up startup.
    while child.try_wait().ok()?.is_none() {
        if started.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            eprintln!("phonon: listing GPUs took over {timeout:?}; not using them");
            return None;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let output = child.wait_with_output().ok()?;
    Some(format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

/// Which GPU a runtime should offload to, and how to make it see that GPU.
pub struct Target<'a> {
    /// "Vulkan" or "CUDA": the device name prefix the server lists.
    pub kind: &'a str,
    /// Set on every child of this runtime (the tuned runtime's device pin).
    pub env: Vec<(String, String)>,
    /// For a pinned CUDA device: its name; the listing must hold that device alone.
    pub pinned: Option<&'a str>,
}

/// A server that started on a GPU, before the decode floor is applied.
pub struct GpuStart {
    pub server: Server,
    /// The device's name as the runtime lists it ("NVIDIA GeForce RTX 3090").
    pub device: String,
    /// The faster of two measured 32-token decodes; None when neither finished.
    pub tokens_per_s: Option<f64>,
}

/// How long a server may take to become ready and to answer its warm-up.
#[derive(Debug, Clone, Copy)]
struct Limits {
    ready_by: Instant,
    warm_up: Duration,
}

impl Limits {
    /// The CPU server: the model may load slowly (real-time scanning, a busy CPU).
    fn cpu() -> Self {
        Self {
            ready_by: Instant::now() + READY_TIMEOUT,
            warm_up: CORRECTION_TIMEOUT,
        }
    }

    /// A GPU try that must finish by `deadline`.
    fn gpu(deadline: Instant) -> Self {
        Self {
            ready_by: deadline,
            warm_up: left(deadline, GPU_STEP),
        }
    }
}

/// A server on the target GPU of the runtime at `server`, if it lists it and
/// starts, all by `deadline`, with its measured decode speed; otherwise why not.
/// The caller applies the decode floor.
fn gpu_server(
    server: &Path,
    target: &Target,
    model: &Path,
    threads: usize,
    workdir: &Path,
    deadline: Instant,
    selected: Option<&VulkanDevice>,
) -> std::result::Result<GpuStart, String> {
    let kind = target.kind;
    let budget = left(deadline, GPU_STEP);
    if budget.is_zero() {
        return Err("no time left in the GPU budget".into());
    }
    // A failed listing is not an empty one: the runtime not answering
    // `--list-devices` is reported as such, before the selection is resolved
    // against it, so the user is not told their card is missing when the
    // Vulkan runtime could not enumerate devices at all.
    let listing = device_listing(server, &target.env, workdir, budget).ok_or_else(|| {
        format!("could not list {kind} devices (the runtime did not answer --list-devices)")
    })?;
    if let Some(name) = target.pinned {
        if !crate::backends::listing_matches(&listing, name) {
            return Err(format!("does not list the chosen {name} alone"));
        }
    }
    let gpu = match selected {
        Some(selected) => {
            selected_vulkan_device(&listing, selected).map_err(|error| error.to_string())?
        }
        None => pick_device(&listing, kind).ok_or_else(|| format!("lists no {kind} device"))?,
    };
    let device = device_name(&listing, &gpu).unwrap_or_else(|| gpu.clone());
    let limits = Limits::gpu(deadline);
    let main = Server::spawn(
        server,
        model,
        threads,
        Some(&gpu),
        &target.env,
        workdir,
        limits,
    )
    .map_err(|error| format!("{device} did not start ({error:#})"))?;
    // Twice: the first Vulkan run after an install compiles the GPU's shaders
    // (3090: 66 tokens/s cold, 300 warm).
    let tokens_per_s = [
        decode_rate(&main.base, left(deadline, GPU_STEP)),
        decode_rate(&main.base, left(deadline, GPU_STEP)),
    ]
    .into_iter()
    .flatten()
    .reduce(f64::max);
    Ok(GpuStart {
        server: main,
        device,
        tokens_per_s,
    })
}

/// A started GPU server that decodes at `floor` tokens/s or faster; otherwise why
/// not (the server is dropped, which stops it).
fn fast_enough(start: GpuStart, floor: f64) -> std::result::Result<GpuStart, String> {
    match start.tokens_per_s {
        Some(rate) if rate >= floor => Ok(start),
        Some(rate) => Err(format!(
            "{} decodes {rate:.0} tokens/s, under the {floor:.0} tokens/s floor",
            start.device
        )),
        None => Err(format!("{} finished no speed probe", start.device)),
    }
}

/// What `Corrector::start_with` asks of the machine: adapter detection, the tuned
/// build, and the servers. `RealProbes` is the machine; the tests use fakes.
pub trait Probes: Send + Sync {
    /// Whether the machine has an NVIDIA, AMD or Intel GPU. Without one no
    /// Vulkan device listing runs (unless `compute` forces Vulkan).
    fn gpu_vendor(&self) -> bool;
    /// The tuned CUDA runtime for this machine; Ok(None) when the manifest has no
    /// build for it, Err(reason) when there is no manifest or it failed.
    fn tuned(&self) -> std::result::Result<Option<crate::backends::Accelerated>, String>;
    /// A server on `target`'s GPU through the runtime `server` (None: the bundled
    /// runtime), by `deadline`.
    fn gpu(
        &self,
        server: Option<&Path>,
        target: &Target,
        deadline: Instant,
    ) -> std::result::Result<GpuStart, String>;
    /// A server on the CPU; `lean`: the saturated-CPU fallback's thread count.
    fn cpu(&self, lean: bool) -> Result<Server>;
}

/// The real machine: the installed runtime and model.
struct RealProbes {
    server: PathBuf,
    model: PathBuf,
    /// Every server runs from the CPU runtime's directory (see `server_command`).
    workdir: PathBuf,
    logical_cpus: usize,
    backends: Option<String>,
}

impl RealProbes {
    fn new(backends: Option<&str>) -> Result<Self> {
        let (server, model) = runtime_files()?;
        let workdir = server.parent().unwrap_or(Path::new(".")).to_path_buf();
        Ok(Self {
            server,
            model,
            workdir,
            logical_cpus: std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(2),
            backends: backends.map(str::to_string),
        })
    }
}

impl Probes for RealProbes {
    fn gpu_vendor(&self) -> bool {
        gpu_vendor_present()
    }

    fn tuned(&self) -> std::result::Result<Option<crate::backends::Accelerated>, String> {
        let Some(url) = &self.backends else {
            return Err("none in this release".into());
        };
        let started = Instant::now();
        let prepared = crate::backends::prepare_within(url, crate::backends::PREPARE_BUDGET);
        eprintln!(
            "phonon: tuned GPU runtime prepared in {} ms",
            started.elapsed().as_millis()
        );
        prepared.map_err(|error| format!("unavailable ({error:#})"))
    }

    fn gpu(
        &self,
        server: Option<&Path>,
        target: &Target,
        deadline: Instant,
    ) -> std::result::Result<GpuStart, String> {
        let selected = crate::settings::Settings::load().vulkan_gpu();
        gpu_server(
            server.unwrap_or(&self.server),
            target,
            &self.model,
            thread_count(self.logical_cpus),
            &self.workdir,
            deadline,
            selected.as_ref().filter(|_| target.kind == "Vulkan"),
        )
    }

    fn cpu(&self, lean: bool) -> Result<Server> {
        let threads = if lean {
            lean_threads(self.logical_cpus)
        } else {
            thread_count(self.logical_cpus)
        };
        Server::cpu(&self.server, &self.model, threads)
    }
}

impl Server {
    /// The CPU runtime's server on the CPU, from its own directory.
    fn cpu(server: &Path, model: &Path, threads: usize) -> Result<Self> {
        let workdir = server.parent().unwrap_or(Path::new("."));
        Self::spawn(server, model, threads, None, &[], workdir, Limits::cpu())
    }

    /// Start a server and wait until the model answers its health check.
    fn spawn(
        server: &Path,
        model: &Path,
        threads: usize,
        gpu: Option<&str>,
        env: &[(String, String)],
        workdir: &Path,
        limits: Limits,
    ) -> Result<Self> {
        let port = free_port()?;
        let mut command = server_command(server, env, workdir)?;
        command
            .arg("-m")
            .arg(model)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("-c")
            .arg("2048")
            .arg("-t")
            .arg(threads.to_string())
            // No repacked second copy of the weights: it held 1.14 GB of private
            // memory next to the 943 MB mapped model (win-beta.1 report: 2.7 GB,
            // laptop slowed; reproduced 2.58 GB peak on the clean VM, 2026-11-07).
            // Measured on a 9950X3D, 8 threads, b12132: decode 52.6 vs 52.5 t/s,
            // 16-token prefill 480 vs 548 t/s (about 4 ms per dictation), 64-token
            // prefill 1072 vs 704 t/s.
            .arg("--no-repack")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        match gpu {
            Some(device) => {
                command.arg("--device").arg(device).arg("-ngl").arg("99");
                // Prompt-lookup drafts: the refiner mostly copies its transcript, so 2-token
                // n-grams from the prompt propose up to 16 tokens that one batched pass verifies.
                // Greedy output is unchanged. 17 of the owner's dictations replayed on an RTX 3090
                // through Vulkan (b12132, warm, 2 passes each): decode 4.25-4.45 -> 2.57-2.72 ms per
                // token, total 2.35-2.46 -> 1.43-1.51 s, outputs identical 17/17 in every pass.
                // One slot: the streamed dictation (lx::live) aborts its background refine before
                // the correction it waits for, so nothing needs a second one, and a second slot's
                // first request compiled new GPU kernels for 3.1 s. Linux only: the Windows builds
                // are unmeasured with these.
                #[cfg(target_os = "linux")]
                command.args([
                    "--spec-type",
                    "ngram-simple",
                    "--spec-ngram-simple-size-n",
                    "2",
                    "--spec-ngram-simple-size-m",
                    "16",
                    "-np",
                    "1",
                ]);
            }
            // Nothing leaves the CPU: no layers, and no ops offloaded for big batches.
            None => {
                command.arg("--device").arg("none").arg("-ngl").arg("0");
            }
        }
        #[cfg(target_os = "linux")]
        let log_path = {
            // No host-memory prompt cache (default up to 8 GiB): one client and one
            // prompt prefix, which the slot's own KV cache already reuses. The server's
            // private memory grew 125 -> 174 MB over ten dictations without this
            // (Ubuntu QA VM, 2026-11-10). Linux only: Windows keeps its server as it was.
            command.arg("--cache-ram").arg("0");
            // A pipe that nobody drains fills during model loading on Linux.
            // Keep diagnostics on disk so startup and later requests cannot block.
            let logs = crate::paths::data_root().join("logs");
            std::fs::create_dir_all(&logs)?;
            let path = logs.join(format!("llama-server-{port}.log"));
            let log = std::fs::File::create(&path).context("create the correction server log")?;
            command.stdout(Stdio::null()).stderr(log);
            // Kill the server when Phonon dies, however it dies: a `pkill phonon`
            // left the old server running with 2 GB (QA VM, 2026-11-07). The signal
            // follows the spawning thread, which is the main thread here. SIGKILL, not
            // SIGTERM: llama-server's own SIGTERM shutdown can hang, and one did after a
            // `pkill phonon` (main thread inside the handler, SIGTERM blocked, 1.1 GB
            // left for 13 minutes; QA VM, 2026-11-10). The server keeps no state to save.
            use std::os::unix::process::CommandExt;
            unsafe {
                command.pre_exec(|| {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
            path
        };
        let mut child = command
            .spawn()
            .with_context(|| format!("start {}", server.display()))?;
        #[cfg(windows)]
        let job = kill_with_parent(&child);

        let base = format!("http://127.0.0.1:{port}");
        let started = Instant::now();
        loop {
            if let Some(status) = child.try_wait()? {
                #[cfg(target_os = "linux")]
                let stderr = std::fs::read_to_string(&log_path).unwrap_or_default();
                #[cfg(not(target_os = "linux"))]
                let mut stderr = String::new();
                #[cfg(not(target_os = "linux"))]
                if let Some(mut pipe) = child.stderr.take() {
                    let _ = pipe.read_to_string(&mut stderr);
                }
                bail!(
                    "llama-server exited with {status} before it was ready: {}",
                    stderr
                        .lines()
                        .rev()
                        .take(12)
                        .collect::<Vec<_>>()
                        .join(" | ")
                );
            }
            if http::agent()
                .get(&format!("{base}/health"))
                .timeout(Duration::from_secs(5))
                .call()
                .is_ok()
            {
                break;
            }
            if Instant::now() >= limits.ready_by {
                let _ = child.kill();
                let _ = child.wait();
                bail!(
                    "llama-server did not become ready within {:?}",
                    started.elapsed()
                );
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        // Windows pipes are never drained after startup; a chatty server would fill
        // them and block. The server logs little after it is ready, but drop them.
        #[cfg(not(target_os = "linux"))]
        {
            child.stdout.take();
            child.stderr.take();
        }
        let server = Self {
            child: Some(child),
            base,
            #[cfg(windows)]
            job,
        };
        // warm-up, as on the iPhone and Android: loads the weights' pages and caches the prompt head
        if !limits.warm_up.is_zero() {
            let _ = correct_one_within(
                &server.base,
                "warm up",
                DEFAULT_MODE,
                &[],
                limits.warm_up,
                None,
            );
            #[cfg(target_os = "linux")]
            if gpu.is_some() {
                warm_draft_shapes(&server.base, limits.warm_up);
            }
        }
        Ok(server)
    }
}

/// Run every batch size a draft verification can use (1 to 17 tokens) once, plus two corrections
/// that draft, so the GPU kernels they need are built before the first dictation. Vulkan builds a
/// kernel the first time a shape runs, and until the driver has cached it that took 0.4 to 1.3 s
/// per size on an RTX 3090 (and 3.1 s for one cold prompt); afterwards the driver's disk cache
/// makes this pass take about 0.3 s.
#[cfg(target_os = "linux")]
fn warm_draft_shapes(base: &str, timeout: Duration) {
    let started = Instant::now();
    let filler = "one two three four five six seven eight nine ten eleven twelve thirteen \
                  fourteen fifteen sixteen seventeen eighteen nineteen twenty";
    let Ok(tokens) = tokenize(base, filler) else {
        return;
    };
    for k in 1..=tokens.len().min(17) {
        let _ = http::agent()
            .post(&format!("{base}/completion"))
            .timeout(timeout)
            .send_json(serde_json::json!({
                "prompt": &tokens[..k], "n_predict": 1, "temperature": 0.0,
                "cache_prompt": false, "stream": false,
            }));
    }
    for text in [
        "so I think we should move the meeting to thursday because the build is still failing",
        "Okay, can you check whether the server is up and send me the logs when you get a chance?",
    ] {
        let _ = correct_one_within(base, text, DEFAULT_MODE, &[], timeout, None);
    }
    eprintln!(
        "phonon: correction kernels warmed in {} ms",
        started.elapsed().as_millis()
    );
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        if self.job != 0 {
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.job as _) };
        }
    }
}

/// Token ids from the model's own tokeniser. Special tokens in the text are
/// parsed; no BOS is added, because the prompt carries `<|startoftext|>`.
fn tokenize(base: &str, text: &str) -> Result<Vec<serde_json::Value>> {
    let value: serde_json::Value = http::agent()
        .post(&format!("{base}/tokenize"))
        .timeout(Duration::from_secs(10))
        .send_json(serde_json::json!({ "content": text, "add_special": false }))?
        .into_json()
        .context("read tokenize reply")?;
    value
        .get("tokens")
        .and_then(|t| t.as_array())
        .cloned()
        .ok_or_else(|| anyhow!("tokenize reply has no tokens ({})", fields(&value)))
}

/// Correct one transcript on the server at `base`, with the personal dictionary
/// when there is one (`crate::dictionary`; an empty one changes nothing). Each
/// request's completion may take `timeout`.
fn correct_at(
    base: &str,
    raw: &str,
    mode: &str,
    dictionary: Option<&crate::dictionary::DictionaryFile>,
    timeout: Duration,
    abort: Option<&AtomicBool>,
) -> Result<String> {
    if raw.trim().is_empty() {
        return Ok(String::new());
    }
    let prepared = dictionary.and_then(|dictionary| crate::dictionary::prepare(dictionary, raw));
    let (input, vocabulary) = match &prepared {
        Some(prepared) => (prepared.input.as_str(), prepared.vocabulary.as_slice()),
        None => (raw, &[][..]),
    };
    // A long transcript is corrected in sentence groups: the prompt plus its output
    // budget must fit the server's context, or the answer stops mid-text (410 s
    // dictation: "n_tokens = 2047, truncated = 1", the tail lost) or the request
    // fails (900 s: "request (3239 tokens) exceeds the available context size").
    let mut parts = Vec::new();
    let mut guard_fired = false;
    for group in sentence_groups(input, GROUP_WORDS) {
        let (text, fired) = correct_one_within(base, &group, mode, vocabulary, timeout, abort)?;
        guard_fired |= fired;
        parts.push(text);
    }
    Ok(finish(
        raw,
        parts.join(" "),
        guard_fired,
        mode,
        dictionary.zip(prepared.as_ref()),
        number_pass_on_in(&crate::paths::data_root()),
    ))
}

/// The output stage after the refiner. `dictionary`: the personal dictionary and
/// what `dictionary::prepare` sent, `None` without one.
pub fn finish(
    raw: &str,
    text: String,
    guard_fired: bool,
    mode: &str,
    dictionary: Option<(
        &crate::dictionary::DictionaryFile,
        &crate::dictionary::Prepared,
    )>,
    number_pass: bool,
) -> String {
    let mut text = text;
    // a one-word term the refiner swapped for another goes back (the sidecar does this
    // right after its guard), then the exact replacements, as safe_polish_output does
    let replace = |text: String| match dictionary {
        Some((dictionary, _)) => crate::dictionary::apply_replacements(dictionary, &text),
        None => text,
    };
    if let Some((_, prepared)) = dictionary {
        text = crate::dictionary::restore_terms(&prepared.input, &text, &prepared.vocabulary);
    }
    // a length-guard fallback is the raw transcript and stays as it is, as on the Mac
    if guard_fired {
        return replace(text);
    }
    // the shared output stage, same as the Mac engine: the opener the refiner dropped
    // back in front (phonon_llm::opener), then numbered steps one per line
    // (phonon_llm::linebreak); greeting and sign-off lines are for email only, and
    // this corrector does not know the target app, so it never splits them
    let text = phonon_llm::opener::restore(raw, &text, mode);
    let text = replace(text);
    let text = phonon_llm::linebreak::layout(&text, mode, false);
    // then spoken phone numbers, money and dates as digits (phonon_llm::numpass)
    if number_pass {
        return phonon_llm::numpass::apply(raw, &text);
    }
    text
}

/// The number pass switch, the Mac's settings.json `number_pass`: one word in this file in
/// the data root, next to `writing_mode.txt`. "on" turns it on; no file or anything else
/// leaves it off (the default until the do-no-harm audit passes). Read at each dictation,
/// so an edit applies to the next one.
const NUMBER_PASS_FILE: &str = "number_pass.txt";

fn number_pass_on_in(root: &Path) -> bool {
    std::fs::read_to_string(root.join(NUMBER_PASS_FILE))
        .is_ok_and(|text| text.trim().eq_ignore_ascii_case("on"))
}

/// Words per correction request. With the 2048-token context: about 330 transcript
/// tokens, a 68-token prompt head and a 1.5 x 330 + 32 output budget, under 1,000.
const GROUP_WORDS: usize = 250;

/// The transcript split after sentence ends (. ? !) into groups of at most
/// `max_words` words; a run-on sentence longer than that is cut at the word limit.
/// One group, the whole text, when it is short enough.
fn sentence_groups(raw: &str, max_words: usize) -> Vec<String> {
    let words: Vec<&str> = raw.split_whitespace().collect();
    if words.len() <= max_words {
        return vec![raw.trim().to_string()];
    }
    let mut groups = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    let mut sentence: Vec<&str> = Vec::new();
    for word in words {
        sentence.push(word);
        let ends = word.ends_with(['.', '?', '!']);
        if ends || sentence.len() >= max_words {
            if current.len() + sentence.len() > max_words && !current.is_empty() {
                groups.push(current.join(" "));
                current.clear();
            }
            current.append(&mut sentence);
        }
    }
    if current.len() + sentence.len() > max_words && !current.is_empty() {
        groups.push(current.join(" "));
        current.clear();
    }
    current.append(&mut sentence);
    if !current.is_empty() {
        groups.push(current.join(" "));
    }
    groups
}

/// One correction request, with the length guard (true when it kept the raw
/// text); no layout. The completion request is bounded by `timeout`.
fn complete_tokens(
    base: &str,
    tokens: &[serde_json::Value],
    budget: u32,
    timeout: Duration,
) -> Result<String> {
    let value: serde_json::Value = http::agent()
        .post(&format!("{base}/completion"))
        .timeout(timeout)
        .send_json(serde_json::json!({
            "prompt": tokens,
            "n_predict": budget,
            "temperature": 0.0,
            "top_k": 1,
            // the GGUF can carry sampling defaults (general.sampling.*) that
            // llama-server applies; the refiner is trained for plain greedy
            "repeat_penalty": 1.0,
            "cache_prompt": true,
            "stream": false,
        }))
        .context("correction request failed")?
        .into_json()
        .context("read correction reply")?;
    parse_reply(&value)
}

/// The reply was abandoned because `abort` was set (a background refine a newer one replaced).
#[derive(Debug)]
pub struct Aborted;

impl std::fmt::Display for Aborted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("correction aborted")
    }
}

impl std::error::Error for Aborted {}

/// `complete_tokens` with the reply streamed, checking `abort` after every token: closing the
/// connection makes llama-server stop the task, so an abandoned background refine frees the GPU
/// within a token instead of competing with the correction the user waits for. The text is the
/// same greedy output.
fn complete_tokens_abortable(
    base: &str,
    tokens: &[serde_json::Value],
    budget: u32,
    timeout: Duration,
    abort: &AtomicBool,
) -> Result<String> {
    use std::io::BufRead;
    let reply = http::agent()
        .post(&format!("{base}/completion"))
        .timeout(timeout)
        .send_json(serde_json::json!({
            "prompt": tokens,
            "n_predict": budget,
            "temperature": 0.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "cache_prompt": true,
            "stream": true,
        }))
        .context("correction request failed")?;
    let mut text = String::new();
    for line in std::io::BufReader::new(reply.into_reader()).lines() {
        if abort.load(Ordering::Acquire) {
            return Err(Aborted.into());
        }
        let line = line.context("read correction reply")?;
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let value: serde_json::Value =
            serde_json::from_str(data).context("parse correction reply")?;
        text.push_str(&parse_reply(&value)?);
        if value.get("stop").and_then(|s| s.as_bool()) == Some(true) {
            return Ok(text);
        }
    }
    bail!("the correction reply ended early")
}

fn correct_one_within(
    base: &str,
    raw: &str,
    mode: &str,
    vocabulary: &[String],
    timeout: Duration,
    abort: Option<&AtomicBool>,
) -> Result<(String, bool)> {
    let tokens = tokenize(base, &prompt_with(raw, mode, vocabulary))?;
    let budget = output_budget(tokenize(base, raw.trim())?.len() as u32);
    let reply = match abort {
        Some(abort) => complete_tokens_abortable(base, &tokens, budget, timeout, abort)?,
        None => complete_tokens(base, &tokens, budget, timeout)?,
    };
    let (text, fired) = guarded(raw, &reply);
    if fired {
        eprintln!("phonon: length guard kept the raw transcript");
    }
    Ok((text, fired))
}

/// The correction model, resident: a server on the first path of the fallback
/// order that works (tuned CUDA, Vulkan, CPU; see `start_with`), plus (Windows,
/// CPU only) a small fallback server (`LEAN_THREADS` threads) for dictations that
/// start while every core is busy. A GPU server that dies or hangs mid-session
/// is replaced by a CPU one (`correct_with`).
pub struct Corrector {
    main: Mutex<Server>,
    route: Mutex<Route>,
    /// Set when `route` changed after the start (a mid-session fallback), until
    /// `take_route_change` reports it.
    route_changed: AtomicBool,
    probes: Arc<dyn Probes>,
    /// A correction request on a GPU may take this long (`GPU_CORRECTION_TIMEOUT`;
    /// shorter in tests).
    gpu_timeout: Duration,
    lean: Arc<Mutex<Lean>>,
    use_lean: AtomicBool,
    /// The tuned build in use, until the startup check confirms it.
    pending: Option<crate::backends::Installed>,
}

/// A lock that a panicked holder did not poison for good: the data (a server
/// handle, a route) stays usable.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether the server at `base` answers its health check within 5 s.
fn healthy(base: &str) -> bool {
    http::agent()
        .get(&format!("{base}/health"))
        .timeout(Duration::from_secs(5))
        .call()
        .is_ok()
}

/// The fallback server's state. It starts on a background thread: on the QA VM
/// with every vCPU busy, starting it took about 12 s (2026-11-07), and started at
/// key-down that held up the dictation's text by about 7 s.
enum Lean {
    Absent,
    Starting,
    Ready(Server),
    Failed,
}

impl Corrector {
    /// Start the server and wait until the model answers, on the path the
    /// `compute` setting allows. Call after `fetch::ensure_all`. `backends` is the
    /// tuned-runtime manifest URL (see `backends::DEFAULT_MANIFEST`).
    pub fn start(backends: Option<&str>) -> Result<Self> {
        let probes = RealProbes::new(backends)?;
        let compute = crate::settings::Settings::load().compute();
        Self::start_with(compute, Arc::new(probes))
    }

    /// `start` with the machine behind `probes`.
    ///
    /// The fallback order under `Compute::Auto`: a tuned CUDA runtime from the
    /// backend manifest (when there is one and it has a build for this machine),
    /// then a Vulkan GPU (only when an NVIDIA, AMD or Intel adapter is present),
    /// then the CPU. Each GPU path has to list its device, start, and decode at
    /// `MIN_GPU_DECODE` or faster before it is used. A forced path (`cuda`,
    /// `vulkan`) skips the vendor check and the floor (any measured speed will do)
    /// and still ends on the CPU when it fails; `cpu` tries no GPU at all. The CPU
    /// server failing to start is the only error.
    pub fn start_with(compute: Compute, probes: Arc<dyn Probes>) -> Result<Self> {
        let floor = if compute == Compute::Auto {
            MIN_GPU_DECODE
        } else {
            f64::MIN_POSITIVE
        };
        let forced =
            |path: &str| format!("compute is set to {} ({path} not tried)", compute.name());
        let mut skipped = Vec::new();

        match compute {
            Compute::Auto | Compute::Cuda => match probes.tuned() {
                Ok(Some(tuned)) => {
                    let target = Target {
                        kind: "CUDA",
                        env: tuned.env(),
                        pinned: Some(&tuned.device.name),
                    };
                    let deadline = Instant::now() + GPU_BUDGET;
                    let mut failures = Vec::new();
                    // the manifest's build first, then earlier builds still on disk
                    for candidate in &tuned.servers {
                        let build = candidate
                            .parent()
                            .and_then(|dir| dir.file_name())
                            .map(|name| name.to_string_lossy().into_owned())
                            .unwrap_or_else(|| tuned.id.clone());
                        match probes
                            .gpu(Some(candidate), &target, deadline)
                            .and_then(|start| fast_enough(start, floor))
                        {
                            Ok(start) => {
                                let route = Route {
                                    path: ComputePath::TunedCuda {
                                        build,
                                        device: tuned.device.name.clone(),
                                    },
                                    skipped,
                                };
                                eprintln!(
                                    "phonon: correction runs on {} ({:.0} tokens/s)",
                                    route.describe(),
                                    start.tokens_per_s.unwrap_or(0.0)
                                );
                                let mut corrector = Self::new(start.server, route, probes);
                                corrector.pending =
                                    candidate.parent().map(|dir| crate::backends::Installed {
                                        id: tuned.id.clone(),
                                        dir: dir.to_path_buf(),
                                    });
                                return Ok(corrector);
                            }
                            Err(reason) => {
                                eprintln!("phonon: tuned CUDA build {build}: {reason}");
                                failures.push(format!("{build} {reason}"));
                            }
                        }
                    }
                    let reason = if failures.is_empty() {
                        "no build on disk".to_string()
                    } else {
                        failures.join(", ")
                    };
                    skipped.push(Skipped {
                        path: TUNED_CUDA,
                        reason,
                    });
                }
                Ok(None) => skipped.push(Skipped {
                    path: TUNED_CUDA,
                    reason: "no build for this machine".into(),
                }),
                Err(reason) => skipped.push(Skipped {
                    path: TUNED_CUDA,
                    reason,
                }),
            },
            Compute::Vulkan => skipped.push(Skipped {
                path: TUNED_CUDA,
                reason: forced(TUNED_CUDA),
            }),
            Compute::Cpu => {}
        }

        match compute {
            Compute::Auto | Compute::Vulkan => {
                if compute == Compute::Vulkan || probes.gpu_vendor() {
                    let target = Target {
                        kind: "Vulkan",
                        env: Vec::new(),
                        pinned: None,
                    };
                    let deadline = Instant::now() + GPU_BUDGET;
                    match probes
                        .gpu(None, &target, deadline)
                        .and_then(|start| fast_enough(start, floor))
                    {
                        Ok(start) => {
                            let route = Route {
                                path: ComputePath::Vulkan {
                                    device: start.device.clone(),
                                    tokens_per_s: start.tokens_per_s.unwrap_or(0.0),
                                },
                                skipped,
                            };
                            eprintln!("phonon: correction runs on {}", route.describe());
                            return Ok(Self::new(start.server, route, probes));
                        }
                        Err(reason) => {
                            eprintln!("phonon: Vulkan: {reason}");
                            skipped.push(Skipped {
                                path: VULKAN,
                                reason,
                            });
                        }
                    }
                } else {
                    skipped.push(Skipped {
                        path: VULKAN,
                        reason: "no NVIDIA, AMD or Intel GPU".into(),
                    });
                }
            }
            Compute::Cuda => skipped.push(Skipped {
                path: VULKAN,
                reason: forced(VULKAN),
            }),
            Compute::Cpu => {}
        }

        let reason = if compute == Compute::Cpu {
            "compute is set to cpu".to_string()
        } else {
            reasons(&skipped)
        };
        let main = probes.cpu(false)?;
        let route = Route {
            path: ComputePath::Cpu { reason },
            skipped,
        };
        eprintln!("phonon: correction runs on {}", route.describe());
        Ok(Self::new(main, route, probes))
    }

    fn new(main: Server, route: Route, probes: Arc<dyn Probes>) -> Self {
        Self {
            main: Mutex::new(main),
            route: Mutex::new(route),
            route_changed: AtomicBool::new(false),
            probes,
            gpu_timeout: GPU_CORRECTION_TIMEOUT,
            lean: Arc::new(Mutex::new(Lean::Absent)),
            use_lean: AtomicBool::new(false),
            pending: None,
        }
    }

    /// Where the correction model runs, and what the start passed over.
    pub fn route(&self) -> Route {
        lock(&self.route).clone()
    }

    fn on_gpu(&self) -> bool {
        lock(&self.route).on_gpu()
    }

    /// The route, once after each mid-session change (for the status file).
    pub fn take_route_change(&self) -> Option<Route> {
        self.route_changed
            .swap(false, Ordering::AcqRel)
            .then(|| self.route())
    }

    /// The startup check passed: a tuned build in use becomes the family's only
    /// build on disk (earlier ones were kept in case this one failed).
    pub fn confirm(&mut self) {
        if self.on_gpu() {
            if let Some(installed) = self.pending.take() {
                installed.confirm();
            }
        }
    }

    /// Move from the GPU to the CPU, after the GPU gave a wrong answer. Earlier
    /// tuned builds stay on disk.
    pub fn fall_back_to_cpu(&mut self) -> Result<()> {
        self.pending = None;
        self.move_to_cpu("failed the startup check").map(|_| ())
    }

    /// Replace the main server with a CPU one; the route becomes the CPU with
    /// `why` (said of the path that was in use) as the reason.
    fn move_to_cpu(&self, why: &str) -> Result<Route> {
        let server = self.probes.cpu(false)?;
        // the old server (dropped here) is stopped
        *lock(&self.main) = server;
        let mut route = lock(&self.route);
        let reason = format!("{} {why}", route.path.name());
        route.path = ComputePath::Cpu { reason };
        eprintln!("phonon: correction moved to {}", route.describe());
        Ok(route.clone())
    }

    /// After a correction on the main server failed `elapsed` into it: why that
    /// server cannot be used any more, if it cannot. Its process exited (a GPU
    /// reset, a driver update, a crash), or, on a GPU, it ran out the GPU timeout
    /// or stops answering its health check. A server that answered with an error
    /// (a bad request) stays.
    fn main_is_gone(&self, elapsed: Duration) -> Option<String> {
        let base = {
            let mut main = lock(&self.main);
            if let Some(status) = main.exited() {
                return Some(format!("server exited mid-session ({status})"));
            }
            main.base.clone()
        };
        if !self.on_gpu() {
            return None;
        }
        if elapsed >= self.gpu_timeout {
            return Some(format!(
                "server did not answer within {} s",
                self.gpu_timeout.as_secs()
            ));
        }
        (!healthy(&base)).then(|| "server stopped answering mid-session".to_string())
    }

    /// Call while idle and at key-down with the machine's busy fraction. The first
    /// time the CPU is saturated this starts the fallback server in the
    /// background (it shares the mapped weights; about 240 MB of its own), so it is
    /// usually ready before the user dictates. Returns whether a saturated
    /// dictation can use it. Windows only: Linux's scheduler degrades gracefully
    /// (QA VM, all 8 vCPUs busy: 1.9x slower, no stall).
    pub fn warm(&self, busy: Option<f64>) -> bool {
        if self.on_gpu() || !cfg!(windows) {
            return false;
        }
        if !busy.is_some_and(|busy| busy >= SATURATED) {
            return false;
        }
        self.spawn_lean()
    }

    /// Start the fallback corrector now, whatever the load (Windows, CPU only):
    /// on a machine that is already saturated when the user first dictates, the
    /// first-busy-moment start in `warm` left that dictation waiting for it
    /// (W2, Windows 11 VM, 2026-11-10: ready 8.1 s and 25.4 s after the load began).
    pub fn start_lean(&self) {
        if !self.on_gpu() && cfg!(windows) {
            self.spawn_lean();
        }
    }

    /// Start the fallback server in the background unless it already started.
    /// Returns whether a saturated dictation can use it.
    fn spawn_lean(&self) -> bool {
        let Ok(mut lean) = self.lean.lock() else {
            return false;
        };
        if matches!(*lean, Lean::Absent) {
            *lean = Lean::Starting;
            let (slot, probes) = (Arc::clone(&self.lean), Arc::clone(&self.probes));
            std::thread::spawn(move || {
                let started = Instant::now();
                let next = match probes.cpu(true) {
                    Ok(server) => {
                        eprintln!(
                            "phonon: {LEAN_THREADS}-thread corrector ready in {} ms",
                            started.elapsed().as_millis()
                        );
                        Lean::Ready(server)
                    }
                    Err(error) => {
                        eprintln!(
                            "phonon: {LEAN_THREADS}-thread corrector did not start: {error:#}"
                        );
                        Lean::Failed
                    }
                };
                if let Ok(mut lean) = slot.lock() {
                    *lean = next;
                }
            });
        }
        !matches!(*lean, Lean::Failed)
    }

    /// Call at key-down with the machine's busy fraction: a saturated CPU sends
    /// this dictation's correction to the fallback server.
    pub fn prepare(&self, busy: Option<f64>) {
        let lean = self.warm(busy);
        self.use_lean.store(lean, Ordering::Release);
    }

    /// Whether the next correction goes to the fallback server.
    pub fn lean(&self) -> bool {
        self.use_lean.load(Ordering::Acquire)
    }

    fn base(&self) -> String {
        if self.lean() {
            // Still starting: wait for it. On a saturated CPU the main server's
            // threads stall each other far longer (9950X3D: no 32-token decode in
            // 120 s; DEVLOG 2026-11-07 9:50 pm).
            let started = Instant::now();
            loop {
                match self.lean.lock().as_deref() {
                    Ok(Lean::Ready(server)) => return server.base.clone(),
                    Ok(Lean::Starting) if started.elapsed() < READY_TIMEOUT => {}
                    _ => break,
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        lock(&self.main).base.clone()
    }

    /// Complete a raw prompt using the resident server without length-guard clamping
    /// (used for offline Meeting Notes summarization).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn complete_prompt(&self, prompt: &str, max_tokens: u32) -> Result<String> {
        let base = self.base();
        let tokens = tokenize(&base, prompt)?;
        let timeout = if !self.lean() && self.on_gpu() {
            self.gpu_timeout
        } else {
            CORRECTION_TIMEOUT
        };
        complete_tokens(&base, &tokens, max_tokens, timeout)
    }

    /// Correct one transcript in the default writing mode.
    pub fn correct(&self, raw: &str) -> Result<String> {
        self.correct_in(raw, DEFAULT_MODE)
    }

    /// Correct one transcript in a writing mode (minimal, casual, formal, prompt).
    pub fn correct_in(&self, raw: &str, mode: &str) -> Result<String> {
        self.correct_recovering(raw, mode, None)
    }

    /// `correct_in` with the personal dictionary (a dictation).
    pub fn correct_with(
        &self,
        raw: &str,
        mode: &str,
        dictionary: &crate::dictionary::DictionaryFile,
    ) -> Result<String> {
        self.correct_recovering(raw, mode, Some(dictionary))
    }

    /// `correct_with` for a background refine (`lx::live`): stops early with `Aborted` when `abort`
    /// is set, and never moves correction to the CPU (the dictation's own correction does that).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub fn correct_abortable(
        &self,
        raw: &str,
        mode: &str,
        dictionary: &crate::dictionary::DictionaryFile,
        abort: &AtomicBool,
    ) -> Result<String> {
        correct_at(
            &self.base(),
            raw,
            mode,
            Some(dictionary),
            self.gpu_timeout,
            Some(abort),
        )
    }

    /// One correction. When it fails because the main server is gone
    /// (`main_is_gone`: exited, or a GPU server that hangs), correction moves to a
    /// new CPU server and this correction is tried once more there; without that,
    /// every later dictation would insert the raw transcript until a restart.
    fn correct_recovering(
        &self,
        raw: &str,
        mode: &str,
        dictionary: Option<&crate::dictionary::DictionaryFile>,
    ) -> Result<String> {
        let lean = self.lean();
        let base = self.base();
        let timeout = if !lean && self.on_gpu() {
            self.gpu_timeout
        } else {
            CORRECTION_TIMEOUT
        };
        let started = Instant::now();
        let error = match correct_at(&base, raw, mode, dictionary, timeout, None) {
            Ok(text) => return Ok(text),
            Err(error) => error,
        };
        // the one-thread fallback server is the CPU already; its failure is the error
        if lean {
            return Err(error);
        }
        let Some(why) = self.main_is_gone(started.elapsed()) else {
            return Err(error);
        };
        eprintln!("phonon: correction failed ({error:#}); the correction {why}");
        if let Err(restart) = self.move_to_cpu(&why) {
            return Err(error.context(format!("the CPU server did not start: {restart:#}")));
        }
        self.route_changed.store(true, Ordering::Release);
        // on Windows a CPU route gets its one-thread fallback for saturated moments
        self.start_lean();
        correct_at(
            &self.base(),
            raw,
            mode,
            dictionary,
            CORRECTION_TIMEOUT,
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_pass_is_off_unless_the_file_says_on() {
        let root = std::env::temp_dir().join(format!("phonon-win-numpass-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        assert!(!number_pass_on_in(&root)); // no file
        for (text, on) in [
            ("off\n", false),
            ("", false),
            ("yes", false),
            ("on\n", true),
            (" ON ", true),
        ] {
            std::fs::write(root.join(NUMBER_PASS_FILE), text).unwrap();
            assert_eq!(number_pass_on_in(&root), on, "{text:?}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A runtime that does not answer `--list-devices` fails the GPU try with
    /// the listing error, not an empty listing that hides the chosen card.
    #[cfg(unix)]
    #[test]
    fn failed_listing_is_an_error_not_an_empty_one() {
        let root = std::env::temp_dir().join(format!("phonon-win-listing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // A server that cannot be started is the runtime not answering
        // `--list-devices`, so `device_listing` yields None.
        let server = root.join("missing-server");
        for kind in ["Vulkan", "CUDA"] {
            let target = Target {
                kind,
                env: Vec::new(),
                pinned: None,
            };
            let Err(error) = gpu_server(
                &server,
                &target,
                Path::new("model"),
                1,
                &root,
                Instant::now() + GPU_STEP,
                None,
            ) else {
                panic!("a failed listing started a GPU server");
            };
            assert!(
                error.contains(&format!("could not list {kind} devices")),
                "{error}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn vulkan_is_listed_only_with_a_gpu_vendors_adapter() {
        let ids = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // RTX 3090 desktop with a Radeon iGPU; an Intel laptop; an AMD APU alone
        assert!(any_gpu_vendor(&ids(&[
            "PCI\\VEN_10DE&DEV_2204&SUBSYS_38811462&REV_A1",
            "PCI\\VEN_1002&DEV_13C0&SUBSYS_00000000&REV_C1",
        ])));
        assert!(any_gpu_vendor(&ids(&[
            "PCI\\VEN_8086&DEV_A7A0&SUBSYS_0B141028&REV_04"
        ])));
        assert!(any_gpu_vendor(&ids(&["pci\\ven_1002&dev_15bf&rev_c4"])));
        // a QEMU VM (virtio-vga, Bochs/stdvga), Microsoft Basic Display, Hyper-V, nothing
        assert!(!any_gpu_vendor(&ids(&[
            "PCI\\VEN_1AF4&DEV_1050&SUBSYS_11001AF4&REV_01"
        ])));
        assert!(!any_gpu_vendor(&ids(&[
            "PCI\\VEN_1234&DEV_1111&SUBSYS_11001AF4&REV_02"
        ])));
        assert!(!any_gpu_vendor(&ids(&[
            "ROOT\\BasicDisplay",
            "ROOT\\BasicRender"
        ])));
        assert!(!any_gpu_vendor(&ids(&[
            "VMBUS\\{DA0A7802-E377-4AAC-8E77-0558EB1073F8}"
        ])));
        assert!(!any_gpu_vendor(&[]));
        // a vendor id later in the string (a subsystem id) is not the adapter's vendor
        assert!(!any_gpu_vendor(&ids(&[
            "PCI\\VEN_1AF4&DEV_1050&SUBSYS_VEN_10DE"
        ])));
    }

    #[test]
    fn linux_lists_vulkan_only_with_a_gpu_vendors_card() {
        let root = std::env::temp_dir().join(format!("phonon-win-drm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let card = |name: &str, vendor: &str| {
            let device = root.join(name).join("device");
            std::fs::create_dir_all(&device).unwrap();
            std::fs::write(device.join("vendor"), vendor).unwrap();
        };
        // no /sys/class/drm at all (a container), then an empty one
        assert!(!linux_gpu_vendor_in(&root));
        std::fs::create_dir_all(&root).unwrap();
        assert!(!linux_gpu_vendor_in(&root));
        // a QEMU VM (virtio-gpu), a Hyper-V VM, a connector without a vendor file
        card("card0", "0x1af4\n");
        card("card1", "0x1414\n");
        std::fs::create_dir_all(root.join("card0-Virtual-1")).unwrap();
        assert!(!linux_gpu_vendor_in(&root));
        // a render node is not a card, whatever its vendor
        card("renderD128", "0x10de\n");
        assert!(!linux_gpu_vendor_in(&root));
        // a vendor id must be the whole value, not a prefix of it
        card("card2", "0x10de0\n");
        assert!(!linux_gpu_vendor_in(&root));
        for (name, vendor) in [
            ("card3", "0x10de\n"),
            ("card4", "0x1002"),
            ("card5", "0X8086\n"),
        ] {
            card(name, vendor);
            assert!(linux_gpu_vendor_in(&root), "{vendor:?}");
            std::fs::remove_dir_all(root.join(name)).unwrap();
        }
        assert!(!linux_gpu_vendor_in(&root));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_short_transcript_is_one_group() {
        assert_eq!(
            sentence_groups("  Hello there.  ", 250),
            vec!["Hello there."]
        );
    }

    #[test]
    fn long_transcripts_split_after_sentences_and_keep_every_word() {
        let sentence = "one two three four five six seven eight nine ten.";
        let raw = vec![sentence; 60].join(" "); // 600 words
        let groups = sentence_groups(&raw, 250);
        assert_eq!(groups.len(), 3);
        for group in &groups {
            assert!(group.split_whitespace().count() <= 250);
            assert!(group.ends_with('.'), "cut mid-sentence: {group}");
        }
        assert_eq!(groups.join(" "), raw);
    }

    #[test]
    fn a_run_on_sentence_is_cut_at_the_word_limit() {
        let raw = vec!["word"; 610].join(" ");
        let groups = sentence_groups(&raw, 250);
        assert!(groups.iter().all(|g| g.split_whitespace().count() <= 250));
        assert_eq!(groups.join(" "), raw);
    }

    #[test]
    fn the_prompt_matches_the_iphone_build() {
        let p = prompt("  hello there  ", "minimal");
        assert!(p.starts_with(
            "<|startoftext|><|im_start|>system\nRewrite the raw dictation transcript"
        ));
        assert!(p.contains(
            "do not add or drop content.\nWriting mode: minimal (notes and documents).<|im_end|>"
        ));
        assert!(p.ends_with(
            "<|im_start|>user\nhello there<|im_end|>\n<|im_start|>assistant\n<think></think>"
        ));
    }

    /// Byte-identical to the training-side builders' prompt for every fixture case
    /// Windows and Linux can produce (no screen text, no text before the cursor).
    #[test]
    fn the_prompt_matches_the_training_builder() {
        let fixtures: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/refiner_prompt_cases.json"))
                .unwrap();
        let mut checked = 0;
        for case in fixtures["cases"].as_array().unwrap() {
            if !case["screen_text"].is_null() || !case["before_cursor"].is_null() {
                continue;
            }
            let vocabulary: Vec<String> = case["vocabulary"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            assert_eq!(
                prompt_with(
                    case["transcript"].as_str().unwrap(),
                    case["mode"].as_str().unwrap(),
                    &vocabulary
                ),
                case["prompt"].as_str().unwrap(),
                "{}",
                case["name"]
            );
            checked += 1;
        }
        assert!(checked >= 5);
    }

    #[test]
    fn unknown_modes_fall_back_to_minimal() {
        assert_eq!(
            mode_line("prompt"),
            "Writing mode: prompt (an instruction to an AI assistant)."
        );
        assert_eq!(mode_line("shouting"), mode_line("minimal"));
    }

    #[test]
    fn budget_is_one_and_a_half_times_plus_32() {
        assert_eq!(output_budget(0), 32);
        assert_eq!(output_budget(20), 62);
        assert_eq!(output_budget(401), 633);
    }

    #[test]
    fn the_length_guard_keeps_the_raw_text_on_a_runaway() {
        assert_eq!(
            guarded("one two three", "One, two, three."),
            ("One, two, three.".into(), false)
        );
        assert_eq!(
            guarded("one two three", "  "),
            ("one two three".into(), true)
        );
        let runaway = "word ".repeat(30);
        assert!(guarded("one two three", &runaway).1);
    }

    #[test]
    fn reads_the_completion_content() {
        let reply = serde_json::json!({ "content": "Hello, Fluid Voice.", "stop": true });
        assert_eq!(parse_reply(&reply).unwrap(), "Hello, Fluid Voice.");
        assert!(parse_reply(&serde_json::json!({})).is_err());
        // an error names the fields, never the prompt a reply may echo
        let echo = serde_json::json!({ "prompt": "zebra quartz", "stop": true });
        let error = format!("{:#}", parse_reply(&echo).unwrap_err());
        assert!(!error.contains("zebra"), "{error}");
        assert!(error.contains("prompt, stop"), "{error}");
    }

    #[test]
    fn selects_saved_vulkan_gpu_after_device_reordering() {
        let listing = "backend log\n  Vulkan0: AMD Radeon Vega 10 Graphics (2048 MiB)\n  Vulkan1: NVIDIA GeForce GTX 1650 (4096 MiB, 3000 MiB free)\n  CUDA0: NVIDIA GeForce GTX 1650 (4096 MiB)\n";
        let devices = vulkan_devices(listing);
        assert_eq!(devices.len(), 2);
        let selected = VulkanDevice {
            id: "Vulkan0".into(),
            name: "NVIDIA GeForce GTX 1650".into(),
        };
        assert_eq!(
            selected_vulkan_device(listing, &selected).unwrap(),
            "Vulkan1"
        );
        assert!(selected_vulkan_device("Vulkan0: AMD Radeon Vega 10 Graphics", &selected).is_err());
        assert!(vulkan_devices("Vulkanx: invalid\nVulkan0: \n").is_empty());
    }

    #[test]
    fn identical_vulkan_gpu_names_use_the_saved_id() {
        let listing = "Vulkan0: NVIDIA GeForce RTX 3090 (24000 MiB)\nVulkan1: NVIDIA GeForce RTX 3090 (24000 MiB)";
        let selected = VulkanDevice {
            id: "Vulkan1".into(),
            name: "NVIDIA GeForce RTX 3090".into(),
        };
        assert_eq!(
            selected_vulkan_device(listing, &selected).unwrap(),
            "Vulkan1"
        );
        let missing = VulkanDevice {
            id: "Vulkan2".into(),
            ..selected.clone()
        };
        assert!(selected_vulkan_device(listing, &missing).is_err());
        // If one of two identically named GPUs is removed, the unique remaining card resolves.
        let single_remaining = "Vulkan0: NVIDIA GeForce RTX 3090 (24000 MiB)";
        assert_eq!(
            selected_vulkan_device(single_remaining, &selected).unwrap(),
            "Vulkan0"
        );
        // UI resolver matches by name after enumeration ID reordering.
        let reordered = vec![
            VulkanDevice {
                id: "Vulkan0".into(),
                name: "AMD Radeon Vega 10 Graphics".into(),
            },
            VulkanDevice {
                id: "Vulkan1".into(),
                name: "NVIDIA GeForce GTX 1650".into(),
            },
        ];
        let saved = VulkanDevice {
            id: "Vulkan0".into(),
            name: "NVIDIA GeForce GTX 1650".into(),
        };
        assert_eq!(
            resolve_vulkan_device(&reordered, &saved).unwrap().id,
            "Vulkan1"
        );
    }

    #[test]
    fn picks_the_listed_vulkan_device() {
        let listing = "load_backend: loaded Vulkan backend from ggml-vulkan.dll\n\
            Available devices:\n  Vulkan0: NVIDIA GeForce RTX 3090 (24322 MiB, 23554 MiB free)\n";
        assert_eq!(pick_device(listing, "Vulkan").as_deref(), Some("Vulkan0"));
        assert_eq!(
            device_name(listing, "Vulkan0").as_deref(),
            Some("NVIDIA GeForce RTX 3090")
        );
        assert_eq!(device_name(listing, "Vulkan1"), None);
        assert_eq!(device_name("  Vulkan0:  ", "Vulkan0"), None);
        let two = "Available devices:\n  Vulkan1: AMD Radeon RX 7600 (8176 MiB, 8000 MiB free)\n";
        assert_eq!(pick_device(two, "Vulkan").as_deref(), Some("Vulkan1"));
        // no Vulkan driver (the QA VM): the CPU
        assert_eq!(
            pick_device("Available devices:\n  (none)\n", "Vulkan"),
            None
        );
        assert_eq!(
            pick_device(
                "load_backend: loaded CPU backend from ggml-cpu-zen4.dll",
                "Vulkan"
            ),
            None
        );
    }

    #[test]
    fn picks_the_listed_cuda_device() {
        let listing = "load_backend: loaded CUDA backend from /x/libggml-cuda.so\n\
            load_backend: loaded CPU backend from /x/libggml-cpu-zen4.so\n\
            Available devices:\n  CUDA0: NVIDIA GeForce RTX 3090 (24135 MiB, 18634 MiB free)\n";
        assert_eq!(pick_device(listing, "CUDA").as_deref(), Some("CUDA0"));
        assert_eq!(pick_device(listing, "Vulkan"), None);
        // the module did not load (no driver, CUDA_VISIBLE_DEVICES empty): no device
        let none =
            "ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected\n\
            Available devices:\n";
        assert_eq!(pick_device(none, "CUDA"), None);
    }

    #[test]
    fn correction_threads_follow_physical_cores() {
        assert_eq!(thread_count(1), 1);
        assert_eq!(thread_count(2), 1);
        assert_eq!(thread_count(4), 3);
        assert_eq!(thread_count(8), 4);
        assert_eq!(thread_count(16), 8);
        assert_eq!(thread_count(32), 16);
        assert_eq!(thread_count(64), 16);
    }

    #[test]
    fn fallback_threads_never_exceed_the_main_server() {
        for logical_cpus in [1, 2, 3, 4, 8, 16, 64] {
            let lean = lean_threads(logical_cpus);
            assert!(lean >= 1);
            assert!(lean <= LEAN_THREADS);
            assert!(lean <= thread_count(logical_cpus));
        }
        assert_eq!(lean_threads(2), 1);
    }

    /// A fake `llama-server`: a shell script that answers `--list-devices` with
    /// `listing` and otherwise runs `serve`. No GPU and no model are involved.
    #[cfg(unix)]
    fn fake_server(dir: &Path, listing: &str, serve: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join("llama-server");
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = --list-devices ]; then\n{listing}\nexit 0\nfi\n{serve}\n"
        );
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    #[cfg(unix)]
    #[test]
    fn saved_vulkan_gpu_is_passed_to_the_server() {
        let root = std::env::temp_dir().join(format!("phonon-selected-gpu-{}", std::process::id()));
        let server = fake_server(
            &root,
            "echo 'Vulkan0: AMD Radeon Vega 10 Graphics (2048 MiB)'; echo 'Vulkan1: NVIDIA GeForce GTX 1650 (4096 MiB)'",
            "printf '%s\\n' \"$@\" > arguments; exit 1",
        );
        let target = Target {
            kind: "Vulkan",
            env: Vec::new(),
            pinned: None,
        };
        let selected = VulkanDevice {
            id: "Vulkan0".into(),
            name: "NVIDIA GeForce GTX 1650".into(),
        };
        let result = gpu_server(
            &server,
            &target,
            &root.join("model.gguf"),
            1,
            &root,
            Instant::now() + Duration::from_secs(3),
            Some(&selected),
        );
        assert!(result
            .err()
            .unwrap()
            .contains("NVIDIA GeForce GTX 1650 did not start"));
        let arguments = std::fs::read_to_string(root.join("arguments")).unwrap();
        assert!(arguments.contains("--device\nVulkan1\n"), "{arguments}");
        std::fs::remove_file(root.join("arguments")).unwrap();
        let missing = VulkanDevice {
            name: "missing GPU".into(),
            ..selected
        };
        let result = gpu_server(
            &server,
            &target,
            &root.join("model.gguf"),
            1,
            &root,
            Instant::now() + Duration::from_secs(3),
            Some(&missing),
        );
        assert!(result.err().unwrap().contains("missing GPU is unavailable"));
        assert!(!root.join("arguments").exists());
        let _ = std::fs::remove_dir_all(root);
    }

    /// Every way a tuned CUDA server can fail at start ends in None (the caller
    /// goes on to the next build, Vulkan or the CPU) within the GPU deadline.
    #[cfg(unix)]
    #[test]
    fn a_failing_gpu_server_is_given_up_within_its_deadline() {
        let root = std::env::temp_dir().join(format!("phonon-win-fakegpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let rtx3090 = "echo '  CUDA0: NVIDIA GeForce RTX 3090 (24145 MiB, 21037 MiB free)'";
        let target = Target {
            kind: "CUDA",
            env: vec![("CUDA_VISIBLE_DEVICES".into(), "GPU-test".into())],
            pinned: Some("NVIDIA GeForce RTX 3090"),
        };
        let cases = [
            // the pin did not take: another card, or two cards
            ("wrong-device", "echo '  CUDA0: NVIDIA GeForce RTX 2080 Ti (11000 MiB, 10000 MiB free)'", "exit 1"),
            ("two-devices", "echo '  CUDA0: NVIDIA GeForce RTX 3090 (1 MiB, 1 MiB free)'; echo '  CUDA1: NVIDIA GeForce RTX 3090 (1 MiB, 1 MiB free)'", "exit 1"),
            // the module did not load (old driver, missing library): no device
            ("no-device", "echo 'Available devices:'", "exit 1"),
            // a hung driver during the listing
            ("listing-hangs", "exec sleep 60", "exit 1"),
            // the server crashes while loading
            ("server-crashes", rtx3090, "echo 'CUDA error: no kernel image' >&2; exit 134"),
            // the server never answers its health check
            ("server-hangs", rtx3090, "exec sleep 60"),
        ];
        for (name, listing, serve) in cases {
            let dir = root.join(name);
            let server = fake_server(&dir, listing, serve);
            let started = Instant::now();
            let deadline = started + Duration::from_secs(3);
            let main = gpu_server(
                &server,
                &target,
                &dir.join("model.gguf"),
                1,
                &dir,
                deadline,
                None,
            );
            assert!(main.is_err(), "{name}");
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "{name} took {:?}",
                started.elapsed()
            );
        }
        // no time left: nothing is started at all
        let server = fake_server(&root.join("late"), rtx3090, "exit 1");
        let started = Instant::now();
        let late = gpu_server(&server, &target, &root.join("m"), 1, &root, started, None);
        assert_eq!(
            late.err().as_deref(),
            Some("no time left in the GPU budget")
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        let _ = std::fs::remove_dir_all(&root);
    }

    // ---- the fallback order (`Corrector::start_with`), against a fake machine ----

    /// What the fake machine does for each probe; every call is recorded.
    struct FakeMachine {
        vendor: bool,
        /// None: no manifest in this release; Some(None): no build for this
        /// machine; Some(Some(result)): a build whose server gives `result`.
        tuned: Option<Option<std::result::Result<f64, String>>>,
        vulkan: std::result::Result<f64, String>,
        calls: Mutex<Vec<&'static str>>,
    }

    impl FakeMachine {
        fn new(
            vendor: bool,
            tuned: Option<Option<std::result::Result<f64, String>>>,
            vulkan: std::result::Result<f64, String>,
        ) -> Self {
            Self {
                vendor,
                tuned,
                vulkan,
                calls: Mutex::new(Vec::new()),
            }
        }

        fn called(&self, what: &'static str) {
            lock(&self.calls).push(what);
        }
    }

    /// A stand-in server: no process, an address nothing answers on.
    fn no_server() -> Server {
        Server::from_child(None, "http://127.0.0.1:9")
    }

    impl Probes for FakeMachine {
        fn gpu_vendor(&self) -> bool {
            self.called("vendor");
            self.vendor
        }

        fn tuned(&self) -> std::result::Result<Option<crate::backends::Accelerated>, String> {
            self.called("tuned");
            match &self.tuned {
                None => Err("none in this release".into()),
                Some(None) => Ok(None),
                Some(Some(_)) => Ok(Some(crate::backends::Accelerated {
                    id: "cuda-sm86".into(),
                    servers: vec![PathBuf::from("backends")
                        .join("cuda-sm86-b12132")
                        .join("llama-server")],
                    device: crate::backends::CudaDevice {
                        uuid: "GPU-test".into(),
                        name: "NVIDIA GeForce RTX 3090".into(),
                        cc: (8, 6),
                        pci: "0000:01:00.0".into(),
                    },
                })),
            }
        }

        fn gpu(
            &self,
            server: Option<&Path>,
            target: &Target,
            _deadline: Instant,
        ) -> std::result::Result<GpuStart, String> {
            let result = match (target.kind, server) {
                ("CUDA", Some(_)) => {
                    self.called("cuda");
                    self.tuned.clone().flatten().expect("a tuned build")
                }
                ("Vulkan", None) => {
                    self.called("vulkan");
                    self.vulkan.clone()
                }
                other => panic!("unexpected GPU probe {other:?}"),
            };
            result.map(|rate| GpuStart {
                server: no_server(),
                device: "NVIDIA GeForce RTX 3090".into(),
                tokens_per_s: Some(rate),
            })
        }

        fn cpu(&self, _lean: bool) -> Result<Server> {
            self.called("cpu");
            Ok(no_server())
        }
    }

    #[test]
    fn the_start_takes_the_first_path_that_works_and_says_which() {
        let no_listing = || Err::<f64, String>("lists no Vulkan device".into());
        struct Case {
            name: &'static str,
            compute: Compute,
            machine: FakeMachine,
            calls: &'static [&'static str],
            status: &'static str,
        }
        let cases = [
            Case {
                name: "tuned ok",
                compute: Compute::Auto,
                machine: FakeMachine::new(true, Some(Some(Ok(250.0))), Ok(400.0)),
                calls: &["tuned", "cuda"],
                status: "Speech recognition on the CPU, correction on NVIDIA GeForce RTX 3090 \
                         with the tuned CUDA build cuda-sm86-b12132",
            },
            Case {
                name: "no tuned build, Vulkan ok",
                compute: Compute::Auto,
                machine: FakeMachine::new(true, Some(None), Ok(412.4)),
                calls: &["tuned", "vendor", "vulkan"],
                status: "Speech recognition on the CPU, correction on NVIDIA GeForce RTX 3090 \
                         through Vulkan (412 tokens/s); passed over tuned CUDA: no build for \
                         this machine",
            },
            Case {
                name: "tuned fails, Vulkan under the floor",
                compute: Compute::Auto,
                machine: FakeMachine::new(
                    true,
                    Some(Some(Err("lists no CUDA device".into()))),
                    Ok(41.0),
                ),
                calls: &["tuned", "cuda", "vendor", "vulkan", "cpu"],
                status: "Speech recognition on the CPU, correction on the CPU (tuned CUDA: \
                         cuda-sm86-b12132 lists no CUDA device; Vulkan: NVIDIA GeForce RTX \
                         3090 decodes 41 tokens/s, under the 60 tokens/s floor)",
            },
            Case {
                name: "no GPU vendor, so no device listing",
                compute: Compute::Auto,
                machine: FakeMachine::new(false, None, Ok(400.0)),
                calls: &["tuned", "vendor", "cpu"],
                status: "Speech recognition on the CPU, correction on the CPU (tuned CUDA: none \
                         in this release; Vulkan: no NVIDIA, AMD or Intel GPU)",
            },
            Case {
                name: "forced cpu",
                compute: Compute::Cpu,
                machine: FakeMachine::new(true, Some(Some(Ok(250.0))), Ok(400.0)),
                calls: &["cpu"],
                status: "Speech recognition on the CPU, correction on the CPU (compute is set \
                         to cpu)",
            },
            Case {
                name: "forced vulkan that fails ends on the CPU",
                compute: Compute::Vulkan,
                machine: FakeMachine::new(false, Some(Some(Ok(250.0))), no_listing()),
                calls: &["vulkan", "cpu"],
                status: "Speech recognition on the CPU, correction on the CPU (tuned CUDA: \
                         compute is set to vulkan (tuned CUDA not tried); Vulkan: lists no \
                         Vulkan device)",
            },
            Case {
                name: "forced vulkan below the floor is still used",
                compute: Compute::Vulkan,
                machine: FakeMachine::new(false, None, Ok(20.0)),
                calls: &["vulkan"],
                status: "Speech recognition on the CPU, correction on NVIDIA GeForce RTX 3090 \
                         through Vulkan (20 tokens/s); passed over tuned CUDA: compute is set \
                         to vulkan (tuned CUDA not tried)",
            },
            Case {
                name: "forced cuda without a manifest ends on the CPU",
                compute: Compute::Cuda,
                machine: FakeMachine::new(true, None, Ok(400.0)),
                calls: &["tuned", "cpu"],
                status: "Speech recognition on the CPU, correction on the CPU (tuned CUDA: none \
                         in this release; Vulkan: compute is set to cuda (Vulkan not tried))",
            },
        ];
        for case in cases {
            let machine = Arc::new(case.machine);
            let probes: Arc<dyn Probes> = machine.clone();
            let corrector = Corrector::start_with(case.compute, probes).expect(case.name);
            let route = corrector.route();
            assert_eq!(route.status(), case.status, "{}", case.name);
            assert_eq!(*lock(&machine.calls), case.calls, "{}", case.name);
        }
    }

    #[test]
    fn the_named_path_carries_its_details() {
        let machine = Arc::new(FakeMachine::new(true, Some(Some(Ok(250.0))), Ok(400.0)));
        let corrector = Corrector::start_with(Compute::Auto, machine).unwrap();
        assert_eq!(
            corrector.route(),
            Route {
                path: ComputePath::TunedCuda {
                    build: "cuda-sm86-b12132".into(),
                    device: "NVIDIA GeForce RTX 3090".into(),
                },
                skipped: Vec::new(),
            }
        );
        assert!(corrector.pending.is_some(), "the build waits for the check");
        let machine = Arc::new(FakeMachine::new(false, Some(None), Ok(400.0)));
        let corrector = Corrector::start_with(Compute::Auto, machine).unwrap();
        assert_eq!(
            corrector.route().skipped,
            vec![
                Skipped {
                    path: TUNED_CUDA,
                    reason: "no build for this machine".into()
                },
                Skipped {
                    path: VULKAN,
                    reason: "no NVIDIA, AMD or Intel GPU".into()
                },
            ]
        );
    }

    #[test]
    fn a_gpu_that_fails_the_startup_check_moves_to_the_cpu_and_says_so() {
        let machine = Arc::new(FakeMachine::new(true, Some(None), Ok(400.0)));
        let mut corrector = Corrector::start_with(Compute::Auto, machine).unwrap();
        assert!(corrector.route().on_gpu());
        corrector.fall_back_to_cpu().unwrap();
        let route = corrector.route();
        assert!(!route.on_gpu());
        assert_eq!(
            route.status(),
            "Speech recognition on the CPU, correction on the CPU (Vulkan failed the startup check)"
        );
        // the startup path writes the status itself; no mid-session change is pending
        assert!(corrector.take_route_change().is_none());
    }

    #[test]
    fn the_compute_setting_parses() {
        for compute in [Compute::Auto, Compute::Cpu, Compute::Vulkan, Compute::Cuda] {
            assert_eq!(Compute::parse(compute.name()), Some(compute));
        }
        assert_eq!(Compute::parse(" Vulkan\n"), Some(Compute::Vulkan));
        assert_eq!(Compute::parse("gpu"), None);
    }

    // ---- mid-session recovery, against a fake llama-server process ----

    /// Set on the test binary re-run as a fake llama-server: "port,completions,after"
    /// where `after` ("exit" or "hang") is what happens once it has answered
    /// `completions` completion requests.
    const FAKE_SERVER: &str = "PHONON_TEST_FAKE_LLAMA_SERVER";

    /// The fake llama-server: this test binary, run again with `FAKE_SERVER` set,
    /// so the same fake runs on Windows, Linux and macOS. It answers /health,
    /// /tokenize and /completion, one connection at a time. Without `FAKE_SERVER`
    /// (`cargo test -- --ignored`) it returns at once.
    #[test]
    #[ignore = "a fake llama-server process for the recovery tests"]
    fn fake_llama_server() {
        use std::io::{BufRead, BufReader, Write};
        let Ok(spec) = std::env::var(FAKE_SERVER) else {
            return;
        };
        let parts: Vec<&str> = spec.split(',').collect();
        let port: u16 = parts[0].parse().unwrap();
        let completions: u32 = parts[1].parse().unwrap();
        let after = parts[2].to_string();
        let listener = std::net::TcpListener::bind(("127.0.0.1", port)).unwrap();
        let mut served = 0;
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let mut reader = BufReader::new(stream);
            let mut request = String::new();
            if reader.read_line(&mut request).is_err() {
                continue;
            }
            let mut length = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body = vec![0; length];
            let _ = std::io::Read::read_exact(&mut reader, &mut body);
            let path = request.split_whitespace().nth(1).unwrap_or("");
            let reply = match path {
                "/tokenize" => r#"{"tokens":[1,2,3]}"#.to_string(),
                "/completion" => {
                    if served >= completions {
                        if after == "hang" {
                            std::thread::sleep(Duration::from_secs(3600));
                        }
                        std::process::exit(3);
                    }
                    served += 1;
                    r#"{"content":"Hello there.","timings":{"predicted_per_second":400.0}}"#
                        .to_string()
                }
                _ => r#"{"status":"ok"}"#.to_string(),
            };
            let mut stream = reader.into_inner();
            let _ = write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 Connection: close\r\n\r\n{reply}",
                reply.len()
            );
            let _ = stream.flush();
            if path == "/completion" && served >= completions && after == "exit" {
                std::process::exit(3);
            }
        }
    }

    /// Start the fake llama-server and wait until it answers.
    fn fake_process(completions: u32, after: &str) -> Server {
        let port = free_port().unwrap();
        let child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "polish::tests::fake_llama_server",
                "--ignored",
                "--nocapture",
                "--test-threads",
                "1",
            ])
            .env(FAKE_SERVER, format!("{port},{completions},{after}"))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let server = Server::from_child(Some(child), &format!("http://127.0.0.1:{port}"));
        let started = Instant::now();
        while !healthy(&server.base) {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "the fake server did not start"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        server
    }

    /// A machine whose Vulkan GPU server is a fake process that, after
    /// `completions` corrections, exits or hangs; its CPU server keeps answering.
    struct FlakyGpu {
        completions: u32,
        after: &'static str,
        cpu_starts: Mutex<u32>,
    }

    impl Probes for FlakyGpu {
        fn gpu_vendor(&self) -> bool {
            true
        }
        fn tuned(&self) -> std::result::Result<Option<crate::backends::Accelerated>, String> {
            Ok(None)
        }
        fn gpu(
            &self,
            _server: Option<&Path>,
            _target: &Target,
            _deadline: Instant,
        ) -> std::result::Result<GpuStart, String> {
            Ok(GpuStart {
                server: fake_process(self.completions, self.after),
                device: "Fake GPU".into(),
                tokens_per_s: Some(400.0),
            })
        }
        fn cpu(&self, lean: bool) -> Result<Server> {
            // Windows also starts the one-thread server once on the CPU; not counted
            if !lean {
                *lock(&self.cpu_starts) += 1;
            }
            Ok(fake_process(u32::MAX, "exit"))
        }
    }

    /// The GPU server dies after a good start (a driver update, a GPU reset): the
    /// next correction moves to the CPU, is retried there, and the route says so.
    #[test]
    fn a_gpu_server_that_exits_mid_session_falls_back_to_the_cpu() {
        let machine = Arc::new(FlakyGpu {
            completions: 1,
            after: "exit",
            cpu_starts: Mutex::new(0),
        });
        let corrector = Corrector::start_with(Compute::Auto, machine.clone()).unwrap();
        assert!(corrector.route().on_gpu());
        assert!(!corrector.correct("hello there").unwrap().is_empty());
        assert!(corrector.take_route_change().is_none());
        // the server exits after that answer; wait until it has
        let started = Instant::now();
        while lock(&corrector.main).exited().is_none() {
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "it did not exit"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!corrector.correct("hello there").unwrap().is_empty());
        assert_eq!(*lock(&machine.cpu_starts), 1);
        let route = corrector.take_route_change().expect("the route changed");
        assert!(!route.on_gpu());
        assert!(
            route.status().starts_with(
                "Speech recognition on the CPU, correction on the CPU (Vulkan server exited \
                 mid-session"
            ),
            "{}",
            route.status()
        );
        // reported once; later corrections stay on the CPU without another restart
        assert!(corrector.take_route_change().is_none());
        assert!(!corrector.correct("hello there").unwrap().is_empty());
        assert_eq!(*lock(&machine.cpu_starts), 1);
    }

    /// A GPU server that stops answering is given `gpu_timeout`, not the CPU's
    /// five minutes, then the correction moves to the CPU.
    #[test]
    fn a_hung_gpu_server_falls_back_to_the_cpu_within_the_gpu_timeout() {
        let machine = Arc::new(FlakyGpu {
            completions: 1,
            after: "hang",
            cpu_starts: Mutex::new(0),
        });
        let mut corrector = Corrector::start_with(Compute::Auto, machine.clone()).unwrap();
        corrector.gpu_timeout = Duration::from_secs(2);
        assert!(!corrector.correct("hello there").unwrap().is_empty());
        let started = Instant::now();
        assert!(!corrector.correct("hello there").unwrap().is_empty());
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(*lock(&machine.cpu_starts), 1);
        let route = corrector.take_route_change().expect("the route changed");
        assert_eq!(
            route.path,
            ComputePath::Cpu {
                reason: "Vulkan server did not answer within 2 s".into()
            }
        );
    }

    /// A CPU server that answers with an error is not restarted: only a gone
    /// server is.
    #[test]
    fn a_failing_correction_on_a_live_cpu_server_is_just_an_error() {
        let machine = Arc::new(FakeMachine::new(false, None, Ok(400.0)));
        let corrector = Corrector::start_with(Compute::Auto, machine.clone()).unwrap();
        // the stand-in server's address answers nothing
        assert!(corrector.correct("hello there").is_err());
        assert!(corrector.take_route_change().is_none());
        assert_eq!(
            lock(&machine.calls)
                .iter()
                .filter(|call| **call == "cpu")
                .count(),
            1
        );
    }

    #[test]
    fn deadlines_never_go_negative() {
        let now = Instant::now();
        assert_eq!(left(now, GPU_STEP), Duration::ZERO);
        assert!(left(now + Duration::from_secs(5), GPU_STEP) <= Duration::from_secs(5));
        assert_eq!(left(now + Duration::from_secs(500), GPU_STEP), GPU_STEP);
        let gpu = Limits::gpu(now + Duration::from_secs(5));
        assert!(gpu.warm_up <= Duration::from_secs(5));
        assert!(Limits::cpu().ready_by > now + GPU_BUDGET);
    }
}
