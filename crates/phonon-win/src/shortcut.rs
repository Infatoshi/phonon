//! The dictation shortcut: any single key, or any modifier+key chord.
//!
//! One portable description of a key, shared by the Windows hook (virtual key codes), the Linux
//! reader (evdev codes), the tray menus and the settings window. The setting's text form
//! (`shortcut_mode` in settings.json, `PHONON_WIN_HOTKEY`, `PHONON_HOTKEY`) is parsed here, and
//! every name an older build wrote (`rightctrl`, `ctrlspace`, `f13`, ...) still means the same key.
//!
//! Text forms:
//! - a key alone: `rightctrl`, `leftalt`, `capslock`, `f1`..`f24`, `a`..`z`, `0`..`9`, `space`,
//!   `pause`, `` ` ``, `numpad5`, ...
//! - a chord: modifiers joined by `+`, then the key: `ctrl+space`, `alt+f8`, `ctrl+shift+d`,
//!   `win+space`. Modifiers are `ctrl`/`control`, `alt`/`opt`/`option`, `shift` and
//!   `win`/`super`/`meta`/`cmd`, either side.
//! - any other key by its raw code: `vk:0xa6` (a Windows virtual key) or `evdev:240` (a Linux
//!   input event code), so a media key or a macro pad's key can be bound too.
//!
//! The hooks keep the key in an atomic `u32`: `(modifier bits << 16) | key code`. A key alone is
//! its bare code, so the specs older builds stored (Right Ctrl = `0xA3`, Ctrl+Space = `0x1_0020`)
//! are unchanged.

use anyhow::{bail, Result};

/// The modifier half of a chord: Ctrl, Alt, Shift and Win, either side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Modifiers(u8);

impl Modifiers {
    pub const NONE: Self = Self(0);
    pub const CTRL: Self = Self(1);
    pub const ALT: Self = Self(2);
    pub const SHIFT: Self = Self(4);
    pub const WIN: Self = Self(8);
    const ALL: u8 = 0x0F;

    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn bits(self) -> u8 {
        self.0
    }

    /// `None` for bits outside Ctrl, Alt, Shift and Win.
    pub fn from_bits(bits: u8) -> Option<Self> {
        (bits & !Self::ALL == 0).then_some(Self(bits))
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl std::ops::BitOr for Modifiers {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        self.union(other)
    }
}

/// One physical key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    LeftCtrl,
    RightCtrl,
    LeftAlt,
    RightAlt,
    LeftShift,
    RightShift,
    LeftWin,
    RightWin,
    CapsLock,
    /// F1 to F24.
    F(u8),
    /// 'A' to 'Z'.
    Letter(char),
    /// 0 to 9 on the main row.
    Digit(u8),
    Space,
    Tab,
    Enter,
    Escape,
    Backspace,
    Insert,
    Delete,
    Home,
    End,
    PageUp,
    PageDown,
    PrintScreen,
    ScrollLock,
    Pause,
    Apps,
    Left,
    Right,
    Up,
    Down,
    Grave,
    Minus,
    Equal,
    LeftBracket,
    RightBracket,
    Backslash,
    Semicolon,
    Quote,
    Comma,
    Period,
    Slash,
    /// 0 to 9 on the numeric keypad.
    Numpad(u8),
    NumpadMultiply,
    NumpadAdd,
    NumpadSubtract,
    NumpadDecimal,
    NumpadDivide,
    /// Any other Windows virtual key, 1 to 254.
    WinVk(u32),
    /// Any other Linux evdev key code, 1 to 767.
    EvdevCode(u16),
}

/// The Windows key's name: Linux desktops call it Super.
#[cfg(target_os = "linux")]
const WIN_NAME: &str = "Super";
#[cfg(not(target_os = "linux"))]
const WIN_NAME: &str = "Win";

/// The keys with a fixed name: (key, canonical name, other accepted names, Windows VK, evdev code).
/// Function keys, letters, digits, the keypad digits and raw codes are handled apart.
#[rustfmt::skip]
const NAMED: &[(Key, &str, &[&str], u32, u16)] = &[
    (Key::LeftCtrl, "leftctrl", &["lctrl", "leftcontrol", "lcontrol"], 0xA2, 29),
    (Key::RightCtrl, "rightctrl", &["rctrl", "rightcontrol", "rcontrol"], 0xA3, 97),
    (Key::LeftAlt, "leftalt", &["lalt", "leftoption", "loption"], 0xA4, 56),
    (Key::RightAlt, "rightalt", &["ralt", "altgr", "rightoption", "roption"], 0xA5, 100),
    (Key::LeftShift, "leftshift", &["lshift"], 0xA0, 42),
    (Key::RightShift, "rightshift", &["rshift"], 0xA1, 54),
    (Key::LeftWin, "leftwin", &["lwin", "leftsuper", "lsuper", "leftmeta", "lmeta", "leftcmd", "lcmd"], 0x5B, 125),
    (Key::RightWin, "rightwin", &["rwin", "rightsuper", "rsuper", "rightmeta", "rmeta", "rightcmd", "rcmd"], 0x5C, 126),
    (Key::CapsLock, "capslock", &["caps"], 0x14, 58),
    (Key::Space, "space", &["spacebar"], 0x20, 57),
    (Key::Tab, "tab", &[], 0x09, 15),
    (Key::Enter, "enter", &["return"], 0x0D, 28),
    (Key::Escape, "escape", &["esc"], 0x1B, 1),
    (Key::Backspace, "backspace", &[], 0x08, 14),
    (Key::Insert, "insert", &["ins"], 0x2D, 110),
    (Key::Delete, "delete", &["del"], 0x2E, 111),
    (Key::Home, "home", &[], 0x24, 102),
    (Key::End, "end", &[], 0x23, 107),
    (Key::PageUp, "pageup", &["pgup"], 0x21, 104),
    (Key::PageDown, "pagedown", &["pgdn", "pgdown"], 0x22, 109),
    (Key::PrintScreen, "printscreen", &["print", "prtsc", "prtscr", "sysrq"], 0x2C, 99),
    (Key::ScrollLock, "scrolllock", &["scroll"], 0x91, 70),
    (Key::Pause, "pause", &["break"], 0x13, 119),
    (Key::Apps, "apps", &["menu", "contextmenu", "compose"], 0x5D, 127),
    (Key::Left, "left", &["leftarrow", "arrowleft"], 0x25, 105),
    (Key::Right, "right", &["rightarrow", "arrowright"], 0x27, 106),
    (Key::Up, "up", &["uparrow", "arrowup"], 0x26, 103),
    (Key::Down, "down", &["downarrow", "arrowdown"], 0x28, 108),
    (Key::Grave, "grave", &["`", "backtick", "backquote", "tilde", "~"], 0xC0, 41),
    (Key::Minus, "minus", &["-", "dash", "hyphen"], 0xBD, 12),
    (Key::Equal, "equal", &["=", "equals"], 0xBB, 13),
    (Key::LeftBracket, "leftbracket", &["[", "lbracket", "openbracket"], 0xDB, 26),
    (Key::RightBracket, "rightbracket", &["]", "rbracket", "closebracket"], 0xDD, 27),
    (Key::Backslash, "backslash", &["\\"], 0xDC, 43),
    (Key::Semicolon, "semicolon", &[";"], 0xBA, 39),
    (Key::Quote, "quote", &["'", "apostrophe"], 0xDE, 40),
    (Key::Comma, "comma", &[","], 0xBC, 51),
    (Key::Period, "period", &[".", "dot"], 0xBE, 52),
    (Key::Slash, "slash", &["/"], 0xBF, 53),
    (Key::NumpadMultiply, "numpadmultiply", &["numpad*", "kpmultiply", "kp*"], 0x6A, 55),
    (Key::NumpadAdd, "numpadadd", &["numpadplus", "kpadd", "kpplus"], 0x6B, 78),
    (Key::NumpadSubtract, "numpadsubtract", &["numpadminus", "numpad-", "kpsubtract", "kpminus", "kp-"], 0x6D, 74),
    (Key::NumpadDecimal, "numpaddecimal", &["numpad.", "numpaddot", "kpdecimal", "kpdot", "kp."], 0x6E, 83),
    (Key::NumpadDivide, "numpaddivide", &["numpad/", "numpadslash", "kpdivide", "kpslash", "kp/"], 0x6F, 98),
];

/// evdev codes of the letters, A to Z (the keyboard's rows, not the alphabet).
const EVDEV_LETTERS: [u16; 26] = [
    30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45,
    21, 44,
];
/// evdev codes of the main-row digits, 0 to 9.
const EVDEV_DIGITS: [u16; 10] = [11, 2, 3, 4, 5, 6, 7, 8, 9, 10];
/// evdev codes of the keypad digits, 0 to 9.
const EVDEV_NUMPAD: [u16; 10] = [82, 79, 80, 81, 75, 76, 77, 71, 72, 73];
/// The highest evdev key code (`KEY_MAX`).
const EVDEV_MAX: u16 = 0x2FF;

fn evdev_f(n: u8) -> u16 {
    match n {
        1..=10 => 58 + n as u16,
        11 => 87,
        12 => 88,
        _ => 170 + n as u16, // F13 = 183 .. F24 = 194
    }
}

impl Key {
    fn named(self) -> Option<&'static (Key, &'static str, &'static [&'static str], u32, u16)> {
        NAMED.iter().find(|entry| entry.0 == self)
    }

    /// The modifier this key is, if it is one. Caps Lock is a plain key here.
    pub fn modifier(self) -> Modifiers {
        match self {
            Key::LeftCtrl | Key::RightCtrl => Modifiers::CTRL,
            Key::LeftAlt | Key::RightAlt => Modifiers::ALT,
            Key::LeftShift | Key::RightShift => Modifiers::SHIFT,
            Key::LeftWin | Key::RightWin => Modifiers::WIN,
            _ => Modifiers::NONE,
        }
    }

    pub fn is_modifier(self) -> bool {
        !self.modifier().is_empty()
    }

    /// The key's setting name.
    pub fn canonical(self) -> String {
        match self {
            Key::F(n) => format!("f{n}"),
            Key::Letter(c) => c.to_ascii_lowercase().to_string(),
            Key::Digit(d) => d.to_string(),
            Key::Numpad(d) => format!("numpad{d}"),
            Key::WinVk(vk) => format!("vk:{vk:#04x}"),
            Key::EvdevCode(code) => format!("evdev:{code}"),
            other => other.named().map(|e| e.1).unwrap_or("unknown").to_string(),
        }
    }

    /// The key as the keyboard prints it.
    pub fn label(self) -> String {
        let text = match self {
            Key::F(n) => return format!("F{n}"),
            Key::Letter(c) => return c.to_ascii_uppercase().to_string(),
            Key::Digit(d) => return d.to_string(),
            Key::Numpad(d) => return format!("Numpad {d}"),
            Key::WinVk(vk) => return format!("Key {vk:#04X}").replace("0X", "0x"),
            Key::EvdevCode(code) => return format!("Key code {code}"),
            Key::LeftWin => return format!("Left {WIN_NAME}"),
            Key::RightWin => return format!("Right {WIN_NAME}"),
            Key::LeftCtrl => "Left Ctrl",
            Key::RightCtrl => "Right Ctrl",
            Key::LeftAlt => "Left Alt",
            Key::RightAlt => "Right Alt",
            Key::LeftShift => "Left Shift",
            Key::RightShift => "Right Shift",
            Key::CapsLock => "Caps Lock",
            Key::Space => "Space",
            Key::Tab => "Tab",
            Key::Enter => "Enter",
            Key::Escape => "Esc",
            Key::Backspace => "Backspace",
            Key::Insert => "Insert",
            Key::Delete => "Delete",
            Key::Home => "Home",
            Key::End => "End",
            Key::PageUp => "Page Up",
            Key::PageDown => "Page Down",
            Key::PrintScreen => "Print Screen",
            Key::ScrollLock => "Scroll Lock",
            Key::Pause => "Pause",
            Key::Apps => "Menu",
            Key::Left => "Left Arrow",
            Key::Right => "Right Arrow",
            Key::Up => "Up Arrow",
            Key::Down => "Down Arrow",
            Key::Grave => "`",
            Key::Minus => "-",
            Key::Equal => "=",
            Key::LeftBracket => "[",
            Key::RightBracket => "]",
            Key::Backslash => "\\",
            Key::Semicolon => ";",
            Key::Quote => "'",
            Key::Comma => ",",
            Key::Period => ".",
            Key::Slash => "/",
            Key::NumpadMultiply => "Numpad *",
            Key::NumpadAdd => "Numpad +",
            Key::NumpadSubtract => "Numpad -",
            Key::NumpadDecimal => "Numpad .",
            Key::NumpadDivide => "Numpad /",
        };
        text.to_string()
    }

    /// The key's name in a setting, without modifiers; `None` when it names no key.
    fn parse(name: &str) -> Option<Key> {
        if let Some(entry) = NAMED
            .iter()
            .find(|entry| entry.1 == name || entry.2.contains(&name))
        {
            return Some(entry.0);
        }
        if let Some(hex) = name.strip_prefix("vk:") {
            let hex = hex.trim_start_matches("0x");
            let vk = u32::from_str_radix(hex, 16).ok()?;
            return (1..=254).contains(&vk).then(|| Key::from_win_vk(vk));
        }
        if let Some(code) = name.strip_prefix("evdev:") {
            let code: u16 = code.parse().ok()?;
            return (1..=EVDEV_MAX)
                .contains(&code)
                .then(|| Key::from_evdev(code));
        }
        if let Some(n) = name.strip_prefix('f') {
            if let Ok(n) = n.parse::<u8>() {
                return (1..=24).contains(&n).then_some(Key::F(n));
            }
        }
        for prefix in ["numpad", "kp", "num"] {
            if let Some(d) = name.strip_prefix(prefix) {
                if let Ok(d) = d.parse::<u8>() {
                    return (d <= 9).then_some(Key::Numpad(d));
                }
            }
        }
        let mut chars = name.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if c.is_ascii_alphabetic() {
                return Some(Key::Letter(c.to_ascii_uppercase()));
            }
            if let Some(d) = c.to_digit(10) {
                return Some(Key::Digit(d as u8));
            }
        }
        None
    }

    /// The Windows virtual key; `None` for a Linux-only raw code.
    pub fn win_vk(self) -> Option<u32> {
        Some(match self {
            Key::F(n) => 0x6F + n as u32,
            Key::Letter(c) => c.to_ascii_uppercase() as u32,
            Key::Digit(d) => 0x30 + d as u32,
            Key::Numpad(d) => 0x60 + d as u32,
            Key::WinVk(vk) => vk,
            Key::EvdevCode(_) => return None,
            other => other.named()?.3,
        })
    }

    /// The key a Windows virtual key code names, as a named key where there is one.
    pub fn from_win_vk(vk: u32) -> Key {
        match vk {
            0x30..=0x39 => Key::Digit((vk - 0x30) as u8),
            0x41..=0x5A => Key::Letter(char::from(vk as u8)),
            0x60..=0x69 => Key::Numpad((vk - 0x60) as u8),
            0x70..=0x87 => Key::F((vk - 0x6F) as u8),
            _ => NAMED
                .iter()
                .find(|entry| entry.3 == vk)
                .map(|entry| entry.0)
                .unwrap_or(Key::WinVk(vk)),
        }
    }

    /// The Linux evdev code; `None` for a Windows-only raw code.
    #[cfg_attr(windows, allow(dead_code))]
    pub fn evdev(self) -> Option<u16> {
        Some(match self {
            Key::F(n) => evdev_f(n),
            Key::Letter(c) => EVDEV_LETTERS[(c.to_ascii_uppercase() as u8 - b'A') as usize],
            Key::Digit(d) => EVDEV_DIGITS[d as usize],
            Key::Numpad(d) => EVDEV_NUMPAD[d as usize],
            Key::EvdevCode(code) => code,
            Key::WinVk(_) => return None,
            other => other.named()?.4,
        })
    }

    /// The key an evdev code names, as a named key where there is one.
    pub fn from_evdev(code: u16) -> Key {
        if let Some(i) = EVDEV_LETTERS.iter().position(|&c| c == code) {
            return Key::Letter(char::from(b'A' + i as u8));
        }
        if let Some(d) = EVDEV_DIGITS.iter().position(|&c| c == code) {
            return Key::Digit(d as u8);
        }
        if let Some(d) = EVDEV_NUMPAD.iter().position(|&c| c == code) {
            return Key::Numpad(d as u8);
        }
        if let Some(n) = (1..=24).find(|&n| evdev_f(n) == code) {
            return Key::F(n);
        }
        NAMED
            .iter()
            .find(|entry| entry.4 == code)
            .map(|entry| entry.0)
            .unwrap_or(Key::EvdevCode(code))
    }

    /// The key egui reports, for the settings window's recorder.
    #[cfg(any(windows, target_os = "linux"))]
    pub fn from_egui(key: eframe::egui::Key) -> Option<Key> {
        use eframe::egui::Key as E;
        let name = key.name();
        Some(match key {
            E::ControlLeft => Key::LeftCtrl,
            E::ControlRight => Key::RightCtrl,
            E::AltLeft => Key::LeftAlt,
            E::AltRight => Key::RightAlt,
            E::ShiftLeft => Key::LeftShift,
            E::ShiftRight => Key::RightShift,
            E::SuperLeft => Key::LeftWin,
            E::SuperRight => Key::RightWin,
            E::CapsLock => Key::CapsLock,
            E::ArrowDown => Key::Down,
            E::ArrowLeft => Key::Left,
            E::ArrowRight => Key::Right,
            E::ArrowUp => Key::Up,
            E::Escape => Key::Escape,
            E::Tab => Key::Tab,
            E::Backspace => Key::Backspace,
            E::Enter => Key::Enter,
            E::Space => Key::Space,
            E::Insert => Key::Insert,
            E::Delete => Key::Delete,
            E::Home => Key::Home,
            E::End => Key::End,
            E::PageUp => Key::PageUp,
            E::PageDown => Key::PageDown,
            E::Comma => Key::Comma,
            E::Backslash => Key::Backslash,
            E::Slash => Key::Slash,
            E::OpenBracket => Key::LeftBracket,
            E::CloseBracket => Key::RightBracket,
            E::Backtick => Key::Grave,
            E::Minus => Key::Minus,
            E::Period => Key::Period,
            E::Plus => Key::NumpadAdd,
            E::Equals => Key::Equal,
            E::Semicolon => Key::Semicolon,
            E::Quote => Key::Quote,
            E::ScrollLock => Key::ScrollLock,
            E::PrintScreen => Key::PrintScreen,
            E::Pause => Key::Pause,
            E::Menu => Key::Apps,
            // the letters, the digits and F1 to F24 by their names ("A", "7", "F13")
            _ => {
                let lower = name.to_ascii_lowercase();
                match Key::parse(&lower)? {
                    found @ (Key::Letter(_) | Key::Digit(_) | Key::F(_)) => found,
                    _ => return None,
                }
            }
        })
    }
}

/// The dictation shortcut: a key, and the modifiers that must be held with it (none for a key
/// alone).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shortcut {
    pub key: Key,
    pub mods: Modifiers,
}

/// The modifier names a chord accepts before its key.
fn modifier_named(name: &str) -> Option<Modifiers> {
    Some(match name {
        "ctrl" | "control" | "ctl" => Modifiers::CTRL,
        "alt" | "opt" | "option" => Modifiers::ALT,
        "shift" => Modifiers::SHIFT,
        "win" | "windows" | "super" | "meta" | "cmd" | "command" => Modifiers::WIN,
        _ => return None,
    })
}

fn unknown(text: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "unknown hotkey {text:?}; use a key such as rightctrl, leftctrl, rightalt, rightshift, \
         capslock, f13, f1 to f24, a letter or digit, or a chord such as ctrl+space or ctrl+shift+d"
    )
}

impl Shortcut {
    pub const fn single(key: Key) -> Self {
        Self {
            key,
            mods: Modifiers::NONE,
        }
    }

    /// Parse a setting. Unknown names are an error, so a typo cannot silently leave the user
    /// without a dictation key.
    pub fn parse(text: &str) -> Result<Shortcut> {
        let lower = text.trim().to_ascii_lowercase();
        if lower.is_empty() {
            bail!(unknown(text));
        }
        // the names older builds wrote
        match lower.as_str() {
            "ctrlspace" | "ctrl_space" => {
                return Ok(Self {
                    key: Key::Space,
                    mods: Modifiers::CTRL,
                })
            }
            // a lone "+" is the key, not an empty chord
            "+" | "plus" => return Ok(Self::single(Key::NumpadAdd)),
            _ => {}
        }
        // "Right Ctrl", "right_ctrl", "Page Up": spaces and underscores carry no meaning
        let parts: Vec<String> = lower
            .split('+')
            .map(|part| {
                part.chars()
                    .filter(|c| !c.is_whitespace() && *c != '_')
                    .collect()
            })
            .collect();
        let Some((last, prefix)) = parts.split_last() else {
            bail!(unknown(text));
        };
        let mut mods = Modifiers::NONE;
        for part in prefix {
            let Some(bit) = modifier_named(part) else {
                bail!(unknown(text));
            };
            if mods.contains(bit) {
                bail!("hotkey {text:?} names the same modifier twice");
            }
            mods = mods | bit;
        }
        let Some(key) = Key::parse(last) else {
            if modifier_named(last).is_some() && !prefix.is_empty() {
                bail!("hotkey {text:?} ends in a modifier; add the key to press with it, such as ctrl+space");
            }
            bail!(unknown(text));
        };
        let shortcut = Self { key, mods };
        shortcut.check(text)?;
        Ok(shortcut)
    }

    /// A chord whose key is one of its own modifiers ("ctrl+rightctrl") can never be told apart
    /// from the modifier alone.
    fn check(&self, text: &str) -> Result<()> {
        if self.mods.contains(self.key.modifier()) && self.key.is_modifier() {
            bail!(
                "hotkey {text:?} uses {} both as the key and as its modifier",
                self.key.label()
            );
        }
        Ok(())
    }

    fn valid(self) -> Option<Self> {
        self.check("").ok().map(|_| self)
    }

    /// The setting name to save: `rightctrl`, `ctrlspace`, `alt+f8`, `ctrl+shift+d`, `vk:0xa6`.
    pub fn canonical(&self) -> String {
        if self.mods == Modifiers::CTRL && self.key == Key::Space {
            return "ctrlspace".into();
        }
        let mut text = String::new();
        for (bit, name) in [
            (Modifiers::CTRL, "ctrl"),
            (Modifiers::ALT, "alt"),
            (Modifiers::SHIFT, "shift"),
            (Modifiers::WIN, "win"),
        ] {
            if self.mods.contains(bit) {
                text.push_str(name);
                text.push('+');
            }
        }
        text.push_str(&self.key.canonical());
        text
    }

    /// The shortcut as a user reads it: "Right Ctrl", "Ctrl+Space", "Ctrl+Shift+D".
    pub fn label(&self) -> String {
        let mut text = String::new();
        for (bit, name) in [
            (Modifiers::CTRL, "Ctrl"),
            (Modifiers::ALT, "Alt"),
            (Modifiers::SHIFT, "Shift"),
            (Modifiers::WIN, WIN_NAME),
        ] {
            if self.mods.contains(bit) {
                text.push_str(name);
                text.push('+');
            }
        }
        text.push_str(&self.key.label());
        text
    }

    /// The Windows hook's packed form: `(modifiers << 16) | virtual key`.
    pub fn to_win_spec(self) -> Option<u32> {
        let vk = self.key.win_vk()?;
        Some((u32::from(self.mods.bits()) << 16) | vk)
    }

    pub fn from_win_spec(spec: u32) -> Option<Shortcut> {
        let mods = Modifiers::from_bits(u8::try_from(spec >> 16).ok()?)?;
        let vk = spec & 0xFFFF;
        if !(1..=254).contains(&vk) {
            return None;
        }
        Self {
            key: Key::from_win_vk(vk),
            mods,
        }
        .valid()
    }

    /// The Linux reader's packed form: `(modifiers << 16) | evdev code`.
    #[cfg_attr(windows, allow(dead_code))]
    pub fn to_lx_spec(self) -> Option<u32> {
        let code = self.key.evdev()?;
        Some((u32::from(self.mods.bits()) << 16) | u32::from(code))
    }

    #[cfg_attr(windows, allow(dead_code))]
    pub fn from_lx_spec(spec: u32) -> Option<Shortcut> {
        let mods = Modifiers::from_bits(u8::try_from(spec >> 16).ok()?)?;
        let code = u16::try_from(spec & 0xFFFF).ok()?;
        if !(1..=EVDEV_MAX).contains(&code) {
            return None;
        }
        Self {
            key: Key::from_evdev(code),
            mods,
        }
        .valid()
    }

    /// A key egui reported with the modifiers held, for the settings window.
    #[cfg(any(windows, target_os = "linux"))]
    pub fn from_egui_key(key: eframe::egui::Key, mods: Modifiers) -> Option<Shortcut> {
        let key = Key::from_egui(key)?;
        Self {
            key,
            mods: mods.without(key.modifier()),
        }
        .valid()
    }
}

/// The Windows hook's packed form back to a shortcut.
pub fn decode_win_spec(spec: u32) -> Option<Shortcut> {
    Shortcut::from_win_spec(spec)
}

/// The Linux reader's packed form back to a shortcut.
#[cfg_attr(windows, allow(dead_code))]
pub fn decode_lx_spec(spec: u32) -> Option<Shortcut> {
    Shortcut::from_lx_spec(spec)
}

/// What the settings window's recorder made of a key event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recorded {
    /// The shortcut the user pressed.
    Done(Shortcut),
    /// Esc on its own: recording stops, nothing changes.
    Cancel,
}

/// Turns the key presses and releases of one "Record key" into a shortcut.
///
/// A plain key is taken as it goes down, with the modifiers held then (Ctrl+Space, F8). A
/// modifier alone (Right Ctrl, Left Alt) is taken when every modifier is let go again, so
/// holding Ctrl on the way to Space still records Ctrl+Space. Modifiers pressed and released
/// without a plain key record the last one pressed, with the others as its modifiers.
#[derive(Debug, Default)]
pub struct Recorder {
    /// The modifier keys down now, side by side.
    held: Vec<Key>,
    /// The modifier keys pressed since every modifier was last up, in order.
    pressed: Vec<Key>,
}

impl Recorder {
    pub fn key(&mut self, key: Key, down: bool) -> Option<Recorded> {
        if key.is_modifier() {
            if down {
                if !self.held.contains(&key) {
                    self.held.push(key);
                }
                if !self.pressed.contains(&key) {
                    self.pressed.push(key);
                }
                return None;
            }
            if !self.held.contains(&key) {
                // let go of a key held before recording started
                return None;
            }
            self.held.retain(|k| *k != key);
            if !self.held.is_empty() {
                return None;
            }
            let pressed = std::mem::take(&mut self.pressed);
            let trigger = *pressed.last()?;
            let mods = pressed
                .iter()
                .fold(Modifiers::NONE, |mods, k| mods | k.modifier())
                .without(trigger.modifier());
            let chord = Shortcut { key: trigger, mods };
            return Some(Recorded::Done(
                chord.valid().unwrap_or(Shortcut::single(trigger)),
            ));
        }
        if !down {
            return None;
        }
        if key == Key::Escape && self.held.is_empty() {
            return Some(Recorded::Cancel);
        }
        let mods = self
            .held
            .iter()
            .fold(Modifiers::NONE, |mods, k| mods | k.modifier());
        Some(Recorded::Done(Shortcut { key, mods }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Shortcut {
        Shortcut::parse(text).unwrap_or_else(|e| panic!("{text}: {e:#}"))
    }

    #[test]
    fn every_legacy_name_still_parses() {
        for (names, key) in [
            (&["rightctrl", "right_ctrl", "rctrl"][..], Key::RightCtrl),
            (&["leftctrl", "left_ctrl", "lctrl"], Key::LeftCtrl),
            (&["rightalt", "right_alt", "ralt"], Key::RightAlt),
            (&["rightshift", "right_shift", "rshift"], Key::RightShift),
            (&["capslock", "caps"], Key::CapsLock),
            (&["f13", "F13"], Key::F(13)),
        ] {
            for name in names {
                assert_eq!(parse(name), Shortcut::single(key), "{name}");
            }
        }
        for name in ["ctrlspace", "ctrl_space", "ctrl+space", " Ctrl+Space "] {
            let s = parse(name);
            assert_eq!((s.key, s.mods), (Key::Space, Modifiers::CTRL), "{name}");
            assert_eq!(s.canonical(), "ctrlspace");
            assert_eq!(s.label(), "Ctrl+Space");
        }
    }

    #[test]
    fn typos_and_broken_chords_are_errors() {
        let error = Shortcut::parse("rihgtctrl").unwrap_err().to_string();
        assert!(error.contains("unknown hotkey"), "{error}");
        assert!(error.contains("rightctrl"), "{error}");
        for bad in [
            "",
            "ctrl+",
            "+space",
            "ctrl++space",
            "ctrl",
            "ctrl+alt",
            "ctrl+ctrl+d",
            "ctrl+rightctrl",
            "shift+leftshift",
            "hyper+d",
            "f0",
            "f25",
            "vk:0x00",
            "vk:0x1ff",
            "evdev:0",
            "evdev:9999",
            "numpad10",
            "ab",
        ] {
            assert!(Shortcut::parse(bad).is_err(), "{bad:?} parsed");
        }
    }

    #[test]
    fn any_key_and_any_chord_parse() {
        assert_eq!(parse("F1"), Shortcut::single(Key::F(1)));
        assert_eq!(parse("f24"), Shortcut::single(Key::F(24)));
        assert_eq!(parse("Pause"), Shortcut::single(Key::Pause));
        assert_eq!(parse("left alt"), Shortcut::single(Key::LeftAlt));
        assert_eq!(parse("RWin"), Shortcut::single(Key::RightWin));
        assert_eq!(parse("`"), Shortcut::single(Key::Grave));
        assert_eq!(parse("numpad7"), Shortcut::single(Key::Numpad(7)));
        let s = parse("Ctrl + Shift + D");
        assert_eq!(s.key, Key::Letter('D'));
        assert_eq!(s.mods, Modifiers::CTRL | Modifiers::SHIFT);
        assert_eq!(s.canonical(), "ctrl+shift+d");
        assert_eq!(s.label(), "Ctrl+Shift+D");
        let s = parse("option+f8");
        assert_eq!(
            (s.canonical(), s.label()),
            ("alt+f8".into(), "Alt+F8".into())
        );
        assert_eq!(parse("super+space").canonical(), "win+space");
        assert_eq!(parse("ctrl+-").key, Key::Minus);
        assert_eq!(parse("ctrl+leftalt").canonical(), "ctrl+leftalt");
        // raw codes, normalised to a named key where there is one
        assert_eq!(parse("vk:0xA6").canonical(), "vk:0xa6");
        assert_eq!(parse("vk:0x41"), Shortcut::single(Key::Letter('A')));
        assert_eq!(parse("evdev:240").canonical(), "evdev:240");
        assert_eq!(parse("evdev:97"), Shortcut::single(Key::RightCtrl));
    }

    /// Every key's setting name parses back to it, and its label is not empty.
    #[test]
    fn canonical_names_round_trip() {
        let mut keys: Vec<Key> = NAMED.iter().map(|entry| entry.0).collect();
        keys.extend((1..=24).map(Key::F));
        keys.extend(('A'..='Z').map(Key::Letter));
        keys.extend((0..=9).map(Key::Digit));
        keys.extend((0..=9).map(Key::Numpad));
        keys.extend([Key::WinVk(0xA6), Key::WinVk(0xFE), Key::EvdevCode(240)]);
        for key in keys {
            for mods in [
                Modifiers::NONE,
                Modifiers::CTRL,
                Modifiers::ALT | Modifiers::WIN,
            ] {
                let s = Shortcut { key, mods };
                if s.valid().is_none() {
                    continue;
                }
                assert_eq!(parse(&s.canonical()), s, "{}", s.canonical());
                assert!(!s.label().is_empty());
            }
        }
    }

    #[test]
    fn packed_specs_match_the_old_codes() {
        // the hooks' constants before chords existed
        assert_eq!(parse("rightctrl").to_win_spec(), Some(0xA3));
        assert_eq!(parse("rightalt").to_win_spec(), Some(0xA5));
        assert_eq!(parse("capslock").to_win_spec(), Some(0x14));
        assert_eq!(parse("f13").to_win_spec(), Some(0x7C));
        assert_eq!(parse("ctrlspace").to_win_spec(), Some(0x1_0000 | 0x20));
        assert_eq!(parse("rightctrl").to_lx_spec(), Some(97));
        assert_eq!(parse("f13").to_lx_spec(), Some(183));
        assert_eq!(parse("capslock").to_lx_spec(), Some(58));
        assert_eq!(parse("rightshift").to_lx_spec(), Some(54));
        assert_eq!(parse("rightalt").to_lx_spec(), Some(100));
        // a raw code is only for its own platform
        assert_eq!(parse("vk:0xa6").to_lx_spec(), None);
        assert_eq!(parse("evdev:240").to_win_spec(), None);
    }

    #[test]
    fn packed_specs_round_trip() {
        for text in [
            "rightctrl",
            "ctrlspace",
            "alt+f8",
            "ctrl+shift+d",
            "win+space",
            "pause",
            "f24",
            "numpad0",
            "`",
            "ctrl+leftalt",
        ] {
            let s = parse(text);
            let win = s.to_win_spec().unwrap();
            assert_eq!(decode_win_spec(win), Some(s), "{text} as {win:#x}");
            let lx = s.to_lx_spec().unwrap();
            assert_eq!(decode_lx_spec(lx), Some(s), "{text} as {lx:#x}");
        }
        assert_eq!(decode_win_spec(0), None);
        assert_eq!(decode_win_spec(0x10_0020), None, "bits past Win");
        assert_eq!(decode_win_spec(0x1_00A2), None, "ctrl+leftctrl");
        assert_eq!(decode_lx_spec(0x1000), None);
    }

    #[test]
    fn evdev_codes_are_the_kernels() {
        assert_eq!(Key::Letter('A').evdev(), Some(30));
        assert_eq!(Key::Letter('Q').evdev(), Some(16));
        assert_eq!(Key::Letter('Z').evdev(), Some(44));
        assert_eq!(Key::Letter('M').evdev(), Some(50));
        assert_eq!(Key::Digit(1).evdev(), Some(2));
        assert_eq!(Key::Digit(0).evdev(), Some(11));
        assert_eq!(Key::F(1).evdev(), Some(59));
        assert_eq!(Key::F(10).evdev(), Some(68));
        assert_eq!(Key::F(12).evdev(), Some(88));
        assert_eq!(Key::F(24).evdev(), Some(194));
        assert_eq!(Key::Space.evdev(), Some(57));
        assert_eq!(Key::F(1).win_vk(), Some(0x70));
        assert_eq!(Key::F(24).win_vk(), Some(0x87));
    }

    #[test]
    fn labels_read_like_the_keyboard() {
        assert_eq!(parse("rightctrl").label(), "Right Ctrl");
        assert_eq!(parse("leftalt").label(), "Left Alt");
        assert_eq!(parse("capslock").label(), "Caps Lock");
        assert_eq!(parse("grave").label(), "`");
        assert_eq!(parse("pageup").label(), "Page Up");
        assert_eq!(parse("vk:0xa6").label(), "Key 0xA6");
        assert_eq!(parse("ctrl+alt+delete").label(), "Ctrl+Alt+Delete");
    }

    #[test]
    fn modifier_bits() {
        let both = Modifiers::CTRL | Modifiers::WIN;
        assert!(both.contains(Modifiers::CTRL));
        assert!(!both.contains(Modifiers::ALT));
        assert_eq!(both.bits(), 9);
        assert_eq!(Modifiers::from_bits(9), Some(both));
        assert_eq!(Modifiers::from_bits(16), None);
        assert!(Modifiers::NONE.is_empty());
    }

    fn record(events: &[(Key, bool)]) -> Option<Recorded> {
        let mut recorder = Recorder::default();
        events
            .iter()
            .find_map(|&(key, down)| recorder.key(key, down))
    }

    #[test]
    fn the_recorder_takes_a_modifier_on_its_release() {
        assert_eq!(
            record(&[(Key::RightCtrl, true), (Key::RightCtrl, false)]),
            Some(Recorded::Done(Shortcut::single(Key::RightCtrl)))
        );
        assert_eq!(
            record(&[(Key::LeftAlt, true), (Key::LeftAlt, false)]),
            Some(Recorded::Done(Shortcut::single(Key::LeftAlt)))
        );
        // Ctrl then Right Shift, both let go: Ctrl+Right Shift
        let got = record(&[
            (Key::LeftCtrl, true),
            (Key::RightShift, true),
            (Key::RightShift, false),
            (Key::LeftCtrl, false),
        ]);
        assert_eq!(
            got,
            Some(Recorded::Done(Shortcut {
                key: Key::RightShift,
                mods: Modifiers::CTRL
            }))
        );
        // both Controls: the second, alone
        let got = record(&[
            (Key::LeftCtrl, true),
            (Key::RightCtrl, true),
            (Key::LeftCtrl, false),
            (Key::RightCtrl, false),
        ]);
        assert_eq!(got, Some(Recorded::Done(Shortcut::single(Key::RightCtrl))));
        // a release of a key held before recording started is not a press
        assert_eq!(record(&[(Key::LeftCtrl, false)]), None);
    }

    #[test]
    fn the_recorder_takes_a_plain_key_on_its_press() {
        assert_eq!(
            record(&[(Key::LeftCtrl, true), (Key::Space, true)]),
            Some(Recorded::Done(parse("ctrlspace")))
        );
        assert_eq!(
            record(&[
                (Key::RightCtrl, true),
                (Key::LeftShift, true),
                (Key::Letter('D'), true)
            ]),
            Some(Recorded::Done(parse("ctrl+shift+d")))
        );
        assert_eq!(
            record(&[(Key::F(8), true)]),
            Some(Recorded::Done(parse("f8")))
        );
        assert_eq!(
            record(&[(Key::CapsLock, true)]),
            Some(Recorded::Done(parse("capslock")))
        );
        // Esc alone cancels; with a modifier it is a chord
        assert_eq!(record(&[(Key::Escape, true)]), Some(Recorded::Cancel));
        assert_eq!(
            record(&[(Key::LeftShift, true), (Key::Escape, true)]),
            Some(Recorded::Done(parse("shift+esc")))
        );
    }
}
