//! The global dictation key on Linux, read from evdev.
//!
//! X11 and every Wayland compositor sit on top of the kernel's evdev devices, so
//! reading `/dev/input/event*` sees the key no matter which window has focus or
//! which session type runs. Wayland gives ordinary clients no global key hook.
//! Reading needs the udev rule in `linux/70-phonon.rules` (the .deb installs it;
//! `setup` prints the one-time command otherwise). The key is not swallowed: the focused window still sees a bare
//! Right Control, which does nothing on its own.
//!
//! The key is any key or any modifier+key chord (`shortcut.rs`). For a chord the
//! readers track which modifiers are down across every keyboard, so Ctrl on one
//! keyboard and Space on another still make Ctrl+Space.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use phonon_hotkey::{Action, HoldKeyTapLatch};

use super::inject::VIRTUAL_KEYBOARD_NAME;
use crate::shortcut::{decode_lx_spec, Key, Modifiers, Shortcut};

/// Linux input event codes (linux/input-event-codes.h).
pub const KEY_LEFTCTRL: u16 = 29;
pub const KEY_RIGHTCTRL: u16 = 97;
pub const KEY_LEFTALT: u16 = 56;
pub const KEY_RIGHTALT: u16 = 100;
pub const KEY_LEFTSHIFT: u16 = 42;
pub const KEY_RIGHTSHIFT: u16 = 54;
pub const KEY_LEFTMETA: u16 = 125;
pub const KEY_RIGHTMETA: u16 = 126;
pub const KEY_CAPSLOCK: u16 = 58;
pub const KEY_F13: u16 = 183;
const EV_KEY: u16 = 1;
/// Mouse, joystick and touch buttons (`BTN_MISC` to `BTN_GEAR_UP`): not keys, though a
/// keyboard with a touchpad reports them on the same device.
const BUTTONS: std::ops::RangeInclusive<u16> = 0x100..=0x15F;

/// Resolve a key name (any key or chord, `shortcut::Shortcut::parse`) to the reader's packed
/// spec, `(modifiers << 16) | evdev code`. The names match the Windows build.
pub fn key_code(name: &str) -> Result<u32> {
    let shortcut = Shortcut::parse(name)?;
    shortcut.to_lx_spec().ok_or_else(|| {
        anyhow::anyhow!(
            "hotkey {name:?} is a Windows key code; Linux needs a key name or evdev:NNN"
        )
    })
}

pub fn key_label(code: u32) -> String {
    decode_lx_spec(code)
        .map(|shortcut| shortcut.label())
        .unwrap_or_else(|| "the dictation key".into())
}

/// The key from `PHONON_HOTKEY` (or the Windows name `PHONON_WIN_HOTKEY`), then
/// `shortcut_mode` in settings.json (the settings window), default Right Ctrl.
pub fn configured_key() -> (String, u32) {
    let name = std::env::var("PHONON_HOTKEY")
        .or_else(|_| std::env::var("PHONON_WIN_HOTKEY"))
        .ok()
        .or_else(|| crate::settings::Settings::load().shortcut())
        .unwrap_or_else(|| crate::settings::DEFAULT_SHORTCUT.into());
    let code = key_code(&name).unwrap_or_else(|error| {
        eprintln!("phonon: {error:#}; falling back to rightctrl");
        u32::from(KEY_RIGHTCTRL)
    });
    (key_label(code), code)
}

/// The key the readers act on; it can change while Phonon runs.
static WATCHED: AtomicU32 = AtomicU32::new(KEY_RIGHTCTRL as u32);

/// The key in use right now.
pub fn current_key() -> (String, u32) {
    let code = WATCHED.load(Ordering::Relaxed);
    (key_label(code), code)
}

/// Called on the worker's tick when settings.json changed: follow a key picked
/// in the settings window. Returns the new key's label when it moved.
pub fn follow_settings() -> Option<String> {
    let (label, code) = configured_key();
    if code == WATCHED.swap(code, Ordering::SeqCst) {
        return None;
    }
    // a press of the old key may be half done; start clean on the new one
    if let Some(state) = STATE.get() {
        if let Ok(mut s) = state.lock() {
            s.keys.clear();
            s.latch.reset();
        }
    }
    eprintln!("phonon: dictation key is now {label}");
    Some(label)
}

/// The modifier keys down now, across every keyboard, side by side.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct SidedModifiers {
    ctrl_l: bool,
    ctrl_r: bool,
    alt_l: bool,
    alt_r: bool,
    shift_l: bool,
    shift_r: bool,
    win_l: bool,
    win_r: bool,
}

impl SidedModifiers {
    /// Record a press or release; false when `code` is not a modifier.
    fn set(&mut self, code: u16, down: bool) -> bool {
        let slot = match code {
            KEY_LEFTCTRL => &mut self.ctrl_l,
            KEY_RIGHTCTRL => &mut self.ctrl_r,
            KEY_LEFTALT => &mut self.alt_l,
            KEY_RIGHTALT => &mut self.alt_r,
            KEY_LEFTSHIFT => &mut self.shift_l,
            KEY_RIGHTSHIFT => &mut self.shift_r,
            KEY_LEFTMETA => &mut self.win_l,
            KEY_RIGHTMETA => &mut self.win_r,
            _ => return false,
        };
        *slot = down;
        true
    }

    fn held(&self) -> Modifiers {
        let mut mods = Modifiers::NONE;
        for (down, bit) in [
            (self.ctrl_l || self.ctrl_r, Modifiers::CTRL),
            (self.alt_l || self.alt_r, Modifiers::ALT),
            (self.shift_l || self.shift_r, Modifiers::SHIFT),
            (self.win_l || self.win_r, Modifiers::WIN),
        ] {
            if down {
                mods = mods | bit;
            }
        }
        mods
    }
}

/// The dictation key's own state, apart from the latch: what one key event means.
#[derive(Debug, Default)]
struct Keys {
    /// Devices currently holding the dictation key (or chord).
    held_by: HashSet<u64>,
    /// Devices currently holding a chord (`combo == true`).
    combo_by: HashSet<u64>,
    /// Modifier state per input device id so injector/remapper devices never overwrite each other.
    mods_by: HashMap<u64, SidedModifiers>,
}

/// What one event does to the dictation key.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    Down,
    Up,
    Nothing,
}

impl Keys {
    fn clear(&mut self) {
        self.held_by.clear();
        self.combo_by.clear();
        self.mods_by.clear();
    }

    fn all_mods(&self) -> Modifiers {
        self.mods_by
            .values()
            .fold(Modifiers::NONE, |acc, m| acc | m.held())
    }

    /// Release all tracked state when an input device unplugs or restarts (e.g. `keyd` reload).
    fn disconnect_device(&mut self, device_id: u64) -> Step {
        self.mods_by.remove(&device_id);
        let was_held = !self.held_by.is_empty();
        self.held_by.remove(&device_id);
        self.combo_by.remove(&device_id);
        if was_held && self.held_by.is_empty() {
            Step::Up
        } else {
            Step::Nothing
        }
    }

    /// One EV_KEY event: value 1 = press, 0 = release, 2 = auto-repeat. `latched` is whether a
    /// tap has latched the recording on, so a fresh press must reach the latch to stop it.
    fn step(&mut self, watched: u32, device_id: u64, code: u16, value: i32, latched: bool) -> Step {
        let before = self.all_mods();
        if value != 2 {
            let entry = self.mods_by.entry(device_id).or_default();
            entry.set(code, value == 1);
            if *entry == SidedModifiers::default() {
                self.mods_by.remove(&device_id);
            }
        }
        let trigger = (watched & 0xFFFF) as u16;
        let mods = Modifiers::from_bits((watched >> 16) as u8).unwrap_or(Modifiers::NONE);
        if mods.is_empty() {
            if code != trigger {
                return Step::Nothing;
            }
            return match value {
                1 => {
                    let was_empty = self.held_by.is_empty();
                    self.held_by.insert(device_id);
                    if was_empty || latched {
                        Step::Down
                    } else {
                        Step::Nothing
                    }
                }
                0 => {
                    if self.held_by.remove(&device_id) && self.held_by.is_empty() {
                        Step::Up
                    } else {
                        Step::Nothing
                    }
                }
                _ => Step::Nothing,
            };
        }
        if code == trigger {
            let own = Key::from_evdev(trigger).modifier();
            return match value {
                1 if before.without(own) == mods && (self.held_by.is_empty() || latched) => {
                    self.held_by.insert(device_id);
                    self.combo_by.insert(device_id);
                    Step::Down
                }
                0 if self.combo_by.remove(&device_id) => {
                    self.held_by.remove(&device_id);
                    if self.held_by.is_empty() {
                        Step::Up
                    } else {
                        Step::Nothing
                    }
                }
                _ => Step::Nothing,
            };
        }
        // a required modifier let go (both sides of it) ends the chord
        let released = before.without(self.all_mods());
        if value == 0
            && !self.combo_by.is_empty()
            && !released.is_empty()
            && mods.contains(released)
        {
            self.held_by.clear();
            self.combo_by.clear();
            return Step::Up;
        }
        Step::Nothing
    }
}

struct State {
    latch: HoldKeyTapLatch,
    keys: Keys,
    started: Instant,
    sender: Sender<Action>,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

/// Skip virtual keyboards used solely for synthetic text/snippet injection
/// (while keeping key remappers like `keyd virtual keyboard`, `kanata`, `kmonad`).
fn should_ignore_device_name(name: Option<&str>) -> bool {
    let Some(name) = name else {
        return false;
    };
    if name == VIRTUAL_KEYBOARD_NAME {
        return true;
    }
    let lower = name.trim().to_ascii_lowercase();
    lower.contains("vicinae-snippet")
        || lower == "xdotool"
        || lower.starts_with("ydotool")
        || lower.starts_with("dotool")
}

/// Keyboards Phonon can read now, and those it cannot (permission).
pub fn devices() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut readable = Vec::new();
    let mut denied = Vec::new();
    let Ok(entries) = std::fs::read_dir("/dev/input") else {
        return (readable, denied);
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("event"))
        })
        .collect();
    paths.sort();
    for path in paths {
        let name = device_name(&path);
        if should_ignore_device_name(name.as_deref()) || !is_keyboard(&path) {
            continue;
        }
        match File::open(&path) {
            Ok(_) => readable.push(path),
            Err(_) => denied.push(path),
        }
    }
    (readable, denied)
}

fn sys_dir(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    Some(PathBuf::from(format!("/sys/class/input/{name}/device")))
}

fn device_name(path: &Path) -> Option<String> {
    std::fs::read_to_string(sys_dir(path)?.join("name"))
        .ok()
        .map(|s| s.trim().to_string())
}

/// A device whose key capability bitmap includes the letter row is a keyboard.
/// sysfs prints the bitmap as space-separated hex words, most significant first.
fn is_keyboard(path: &Path) -> bool {
    let Some(dir) = sys_dir(path) else {
        return false;
    };
    let Ok(text) = std::fs::read_to_string(dir.join("capabilities/key")) else {
        return false;
    };
    has_key(&text, 30) && has_key(&text, KEY_LEFTCTRL) // KEY_A and a control key
}

fn has_key(bitmap: &str, code: u16) -> bool {
    let words: Vec<&str> = bitmap.split_whitespace().collect();
    let bits = usize::BITS as usize;
    let index = code as usize / bits;
    if index >= words.len() {
        return false;
    }
    let word = words[words.len() - 1 - index];
    u64::from_str_radix(word, 16).is_ok_and(|w| w >> (code as usize % bits) & 1 == 1)
}

/// One `struct input_event` on 64-bit: timeval (16), type u16, code u16, value i32.
fn parse_event(buf: &[u8; 24]) -> (u16, u16, i32) {
    let kind = u16::from_ne_bytes([buf[16], buf[17]]);
    let code = u16::from_ne_bytes([buf[18], buf[19]]);
    let value = i32::from_ne_bytes([buf[20], buf[21], buf[22], buf[23]]);
    (kind, code, value)
}

static NEXT_DEVICE_ID: AtomicU64 = AtomicU64::new(1);

/// Start one reader thread per keyboard, and a watcher that picks up keyboards
/// plugged in or recreated later (e.g. `keyd` restarts or wireless sleep). Fails only when no keyboard is readable at all.
pub fn install(watched: u32, sender: Sender<Action>) -> Result<()> {
    if STATE
        .set(Mutex::new(State {
            latch: HoldKeyTapLatch::default(),
            keys: Keys::default(),
            started: Instant::now(),
            sender,
        }))
        .is_err()
    {
        bail!("the key reader is already running");
    }
    let (readable, denied) = devices();
    if readable.is_empty() {
        bail!(
            "Phonon cannot read the keyboard ({} keyboard device(s), none readable). Run `{} setup` once.",
            denied.len(),
            super::command_name()
        );
    }
    WATCHED.store(watched, Ordering::SeqCst);
    let open: Arc<Mutex<HashSet<PathBuf>>> = Arc::default();
    let wake = Arc::new((Mutex::new(false), Condvar::new()));
    let mut names = Vec::with_capacity(readable.len());
    for path in readable {
        if let Some(name) = device_name(&path) {
            names.push(name);
        }
        spawn_reader(path, open.clone(), wake.clone());
    }
    if !names.is_empty() {
        eprintln!("phonon: watching keyboards: {}", names.join(", "));
    }
    std::thread::spawn(move || loop {
        {
            let (lock, cvar) = &*wake;
            if let Ok(flag) = lock.lock() {
                if let Ok((mut flag, _)) = cvar.wait_timeout(flag, Duration::from_secs(2)) {
                    *flag = false;
                }
            }
        }
        for path in devices().0 {
            spawn_reader(path, open.clone(), wake.clone());
        }
    });
    Ok(())
}

fn spawn_reader(
    path: PathBuf,
    open: Arc<Mutex<HashSet<PathBuf>>>,
    wake: Arc<(Mutex<bool>, Condvar)>,
) {
    if !open.lock().unwrap().insert(path.clone()) {
        return;
    }
    let device_id = NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed);
    std::thread::spawn(move || {
        if let Ok(mut file) = File::open(&path) {
            let mut buf = [0u8; 24];
            while file.read_exact(&mut buf).is_ok() {
                let (kind, code, value) = parse_event(&buf);
                if kind == EV_KEY && !BUTTONS.contains(&code) {
                    key(device_id, code, value);
                }
            }
        }
        disconnect_device(device_id);
        // unplugged or `keyd` recreated event node: wake watcher right away
        open.lock().unwrap().remove(&path);
        let (lock, cvar) = &*wake;
        if let Ok(mut flag) = lock.lock() {
            *flag = true;
            cvar.notify_one();
        }
    });
}

fn disconnect_device(device_id: u64) {
    let Some(state) = STATE.get() else { return };
    let Ok(mut s) = state.lock() else { return };
    let now = s.started.elapsed().as_nanos() as u64;
    if s.keys.disconnect_device(device_id) == Step::Up {
        let action = s.latch.key_up(now);
        if action != Action::None {
            let _ = s.sender.send(action);
        }
    }
}

/// One key event from any keyboard. Auto-repeat is dropped, as on Windows.
fn key(device_id: u64, code: u16, value: i32) {
    let Some(state) = STATE.get() else { return };
    let Ok(mut s) = state.lock() else { return };
    let now = s.started.elapsed().as_nanos() as u64;
    let latched = s.latch.latched();
    let action = match s.keys.step(
        WATCHED.load(Ordering::Relaxed),
        device_id,
        code,
        value,
        latched,
    ) {
        Step::Down => s.latch.key_down(now),
        Step::Up => s.latch.key_up(now),
        Step::Nothing => Action::None,
    };
    if action != Action::None {
        let _ = s.sender.send(action);
    }
}

pub fn reset_latch() {
    if let Some(state) = STATE.get() {
        if let Ok(mut s) = state.lock() {
            s.latch.reset();
        }
    }
}

/// Whether a tap has latched the recording on, so it may stop by itself. A held key is not.
pub fn latched() -> bool {
    STATE
        .get()
        .and_then(|state| state.lock().ok().map(|s| s.latch.latched()))
        .unwrap_or(false)
}

/// The settings window's key recorder: every key press and release on every readable keyboard,
/// as (key, down), while this lives. Left and right modifiers come through as themselves, which
/// the window's own key events cannot promise on every desktop. `None` when no keyboard is
/// readable (no udev rule yet); the window then falls back to its own key events.
pub struct KeyCapture {
    stop: Arc<AtomicBool>,
    events: Receiver<(Key, bool)>,
}

impl KeyCapture {
    /// The events since the last call.
    pub fn events(&self) -> Vec<(Key, bool)> {
        self.events.try_iter().collect()
    }
}

impl Drop for KeyCapture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

pub fn capture_keys() -> Option<KeyCapture> {
    use std::os::unix::fs::OpenOptionsExt;
    let (readable, _) = devices();
    let files: Vec<File> = readable
        .iter()
        .filter_map(|path| {
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(path)
                .ok()
        })
        .collect();
    if files.is_empty() {
        return None;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let (sender, events) = std::sync::mpsc::channel();
    for mut file in files {
        let stop = stop.clone();
        let sender = sender.clone();
        std::thread::spawn(move || {
            let mut buf = [0u8; 24];
            while !stop.load(Ordering::SeqCst) {
                match file.read_exact(&mut buf) {
                    Ok(()) => {
                        let (kind, code, value) = parse_event(&buf);
                        if kind == EV_KEY && value != 2 && !BUTTONS.contains(&code) {
                            let event = (Key::from_evdev(code), value == 1);
                            if sender.send(event).is_err() {
                                return;
                            }
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(_) => return,
                }
            }
        });
    }
    Some(KeyCapture { stop, events })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_the_windows_build() {
        assert_eq!(key_code("rightctrl").unwrap(), KEY_RIGHTCTRL as u32);
        assert_eq!(key_code(" Right_Ctrl ").unwrap(), KEY_RIGHTCTRL as u32);
        assert_eq!(key_label(key_code("capslock").unwrap()), "Caps Lock");
        assert!(key_code("rihgtctrl").is_err());
        let error = key_code("rihgtctrl").unwrap_err().to_string();
        assert!(error.contains("unknown hotkey") && error.contains("rightctrl"));
        assert_eq!(key_code("f13").unwrap(), KEY_F13 as u32);
        assert!(key_code("vk:0xa6").is_err(), "a Windows code on Linux");
    }

    /// Each key the settings window offers is one the reader can watch, with the same label.
    #[test]
    fn the_settings_window_offers_readable_keys() {
        for (name, label) in crate::settings::SHORTCUTS {
            assert_eq!(key_label(key_code(name).unwrap()), *label);
        }
        assert_eq!(key_label(key_code("ctrlspace").unwrap()), "Ctrl+Space");
    }

    #[test]
    fn capability_bitmap_is_read_from_the_last_word() {
        // a real laptop keyboard (word 0 holds codes 0-63, written last)
        let kb = "1000000000007 ff9f207ac14057ff febeffdfffefffff fffffffffffffffe";
        assert!(has_key(kb, 30));
        assert!(has_key(kb, KEY_RIGHTCTRL));
        // a power button: only KEY_POWER (116)
        assert!(!has_key("10000000000000 0", 30));
    }

    const SPACE: u16 = 57;
    const D: u16 = 32;

    fn run(watched: &str, events: &[(u16, i32)]) -> Vec<Step> {
        let watched = key_code(watched).unwrap();
        let mut keys = Keys::default();
        events
            .iter()
            .map(|&(code, value)| keys.step(watched, 1, code, value, false))
            .filter(|step| *step != Step::Nothing)
            .collect()
    }

    #[test]
    fn ignores_injector_keyboards_but_keeps_keyd() {
        assert!(should_ignore_device_name(Some(VIRTUAL_KEYBOARD_NAME)));
        assert!(should_ignore_device_name(Some(
            "vicinae-snippet-virtual-keyboard"
        )));
        assert!(should_ignore_device_name(Some("ydotoold virtual device")));
        assert!(!should_ignore_device_name(Some("keyd virtual keyboard")));
        assert!(!should_ignore_device_name(Some("SteelSeries Apex Pro TKL")));
    }

    #[test]
    fn duplicate_devices_and_spurious_releases_do_not_stutter() {
        let watched = key_code("rightctrl").unwrap();
        let mut keys = Keys::default();
        // Unmatched release from another device does nothing
        assert_eq!(
            keys.step(watched, 2, KEY_RIGHTCTRL, 0, false),
            Step::Nothing
        );
        // Simultaneous press on device 1 and device 2 fires Down once and Up only when both release
        assert_eq!(keys.step(watched, 1, KEY_RIGHTCTRL, 1, false), Step::Down);
        assert_eq!(
            keys.step(watched, 2, KEY_RIGHTCTRL, 1, false),
            Step::Nothing
        );
        assert_eq!(
            keys.step(watched, 1, KEY_RIGHTCTRL, 0, false),
            Step::Nothing
        );
        assert_eq!(keys.step(watched, 2, KEY_RIGHTCTRL, 0, false), Step::Up);
        // Device disconnect while holding triggers Up
        assert_eq!(keys.step(watched, 1, KEY_RIGHTCTRL, 1, false), Step::Down);
        assert_eq!(keys.disconnect_device(1), Step::Up);
    }

    #[test]
    fn a_single_key_ignores_everything_else() {
        assert_eq!(
            run(
                "rightctrl",
                &[(KEY_RIGHTCTRL, 1), (KEY_RIGHTCTRL, 2), (KEY_RIGHTCTRL, 0)]
            ),
            [Step::Down, Step::Up]
        );
        assert_eq!(
            run("rightctrl", &[(KEY_LEFTCTRL, 1), (KEY_LEFTCTRL, 0)]),
            []
        );
        assert_eq!(
            run("pause", &[(KEY_LEFTSHIFT, 1), (119, 1), (119, 0)]),
            [Step::Down, Step::Up]
        );
    }

    #[test]
    fn a_chord_needs_its_modifiers_and_ends_on_either_release() {
        // Space alone types a space
        assert_eq!(run("ctrlspace", &[(SPACE, 1), (SPACE, 0)]), []);
        // Ctrl+Space, Space let go first
        assert_eq!(
            run(
                "ctrlspace",
                &[
                    (KEY_LEFTCTRL, 1),
                    (SPACE, 1),
                    (SPACE, 2),
                    (SPACE, 0),
                    (KEY_LEFTCTRL, 0)
                ]
            ),
            [Step::Down, Step::Up]
        );
        // Ctrl let go first ends it; the Space release after does nothing more
        assert_eq!(
            run(
                "ctrlspace",
                &[
                    (KEY_RIGHTCTRL, 1),
                    (SPACE, 1),
                    (KEY_RIGHTCTRL, 0),
                    (SPACE, 0)
                ]
            ),
            [Step::Down, Step::Up]
        );
        // one Control of two let go: still held
        assert_eq!(
            run(
                "ctrlspace",
                &[
                    (KEY_LEFTCTRL, 1),
                    (KEY_RIGHTCTRL, 1),
                    (SPACE, 1),
                    (KEY_LEFTCTRL, 0),
                    (SPACE, 0)
                ]
            ),
            [Step::Down, Step::Up]
        );
        // exactly its modifiers: Ctrl+Shift+Space is not Ctrl+Space
        assert_eq!(
            run(
                "ctrlspace",
                &[
                    (KEY_LEFTCTRL, 1),
                    (KEY_LEFTSHIFT, 1),
                    (SPACE, 1),
                    (SPACE, 0)
                ]
            ),
            []
        );
        assert_eq!(
            run(
                "ctrl+shift+d",
                &[
                    (KEY_LEFTCTRL, 1),
                    (KEY_RIGHTSHIFT, 1),
                    (D, 1),
                    (KEY_RIGHTSHIFT, 0)
                ]
            ),
            [Step::Down, Step::Up]
        );
        assert_eq!(
            run("win+space", &[(KEY_LEFTMETA, 1), (SPACE, 1), (SPACE, 0)]),
            [Step::Down, Step::Up]
        );
    }
}
