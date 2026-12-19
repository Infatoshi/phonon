//! The settings window on Windows and Linux: `phonon-win settings`, a separate
//! process the tray starts, so the resident dictation process never loads a UI
//! toolkit and a window crash cannot take dictation down.
//!
//! egui through eframe. Rows follow the Mac's SettingsView
//! (macos/Sources/MainWindow.swift), limited to what this engine acts on. Every
//! change is written to settings.json at once (settings.rs); the running app
//! reads it at the next dictation, and picks up a new key on its next tick.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use eframe::egui;

use crate::history::{self, Entry};
use crate::meetings::{self, MeetingCommand, MeetingNote, MeetingStatus};
use crate::settings::{
    self, BackgroundAudio, ClipboardAfterPaste, MeetingMode, MeetingRule, Settings,
};
use crate::{autostart, dictionary, manifest, mode, paths, polish, shortcut, single};

pub const TITLE: &str = "Phonon";

/// Start the settings window as its own process. Called from the tray.
pub fn open() {
    open_page(Page::General);
}

/// Open a specific page of the Phonon desktop window in its own process.
pub fn open_page(page: Page) {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
            eprintln!("phonon: cannot find this executable to open settings: {error}");
            return;
        }
    };
    let mut command = std::process::Command::new(exe);
    command.args(["settings", "--page", page.arg()]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: the executable is a console program; no console for the window
        command.creation_flags(0x0800_0000);
    }
    match command.spawn() {
        // reap it when it closes
        Ok(mut child) => {
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
        Err(error) => eprintln!("phonon: could not open window: {error}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Home,
    Notes,
    History,
    Dictionary,
    General,
}

impl Page {
    pub fn arg(self) -> &'static str {
        match self {
            Self::Home => "home",
            Self::Notes => "notes",
            Self::History => "history",
            Self::Dictionary => "dictionary",
            Self::General => "general",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "home" => Some(Self::Home),
            "notes" | "meetings" => Some(Self::Notes),
            "general" | "settings" => Some(Self::General),
            "history" => Some(Self::History),
            "dictionary" => Some(Self::Dictionary),
            _ => None,
        }
    }
}

/// Run the window until it is closed. A second copy raises the first (Windows)
/// or exits.
pub fn run(page: Option<Page>) -> Result<()> {
    #[cfg(windows)]
    unsafe {
        // started from a terminal the console stays; started by the tray there is none
        let _ = windows_sys::Win32::System::Console::FreeConsole();
    }
    let root = paths::data_root();
    let Some(_guard) = single::claim_settings_window(&root)? else {
        eprintln!("phonon: the settings window is already open");
        raise_existing();
        return Ok(());
    };
    #[cfg(target_os = "linux")]
    prefer_x11_on_gnome();
    let viewport = egui::ViewportBuilder::default()
        .with_title(TITLE)
        // Wayland and X11 match the window to phonon.desktop (its icon and name)
        .with_app_id("phonon");
    let viewport = match work_area() {
        // inside the screen less the taskbar, centred: Windows otherwise cascades
        // the window from the top left, past the taskbar on a 1280x800 screen
        Some(work) => {
            let fit = Fit::within(work);
            viewport
                .with_inner_size(fit.inner)
                .with_min_inner_size(fit.min)
                .with_position(fit.position)
        }
        None => viewport
            .with_inner_size(Fit::INNER)
            .with_min_inner_size(Fit::MIN),
    };
    // Phonon's icon in the title bar, the taskbar and alt-tab, not eframe's default "e".
    // eframe already links the PNG decoder for this.
    let viewport =
        match eframe::icon_data::from_png_bytes(include_bytes!("../linux/icons/phonon-128.png")) {
            Ok(icon) => viewport.with_icon(icon),
            Err(error) => {
                eprintln!("phonon: the window icon did not decode: {error}");
                viewport
            }
        };
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    let app = App::new(root, page.unwrap_or(Page::General));
    eframe::run_native(
        TITLE,
        options,
        Box::new(move |cc| {
            text_sizes(&cc.egui_ctx);
            theme::apply(&cc.egui_ctx);
            cc.egui_ctx.set_theme(egui::ThemePreference::System);
            #[cfg(target_os = "linux")]
            linux_theme::follow(&cc.egui_ctx);
            Ok(Box::new(app))
        }),
    )
    .map_err(|error| anyhow!("open the settings window: {error}"))
}

/// The window's size and place inside a screen's work area (the screen less
/// the taskbar or panels), in points.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fit {
    inner: egui::Vec2,
    min: egui::Vec2,
    /// The outer top-left corner.
    position: egui::Pos2,
}

impl Fit {
    const INNER: egui::Vec2 = egui::vec2(780.0, 660.0);
    const MIN: egui::Vec2 = egui::vec2(580.0, 440.0);
    /// The title bar and frame around the inner size (Windows 11: a 31-point
    /// title bar and an 8-point resize border below), with room to spare.
    const FRAME: egui::Vec2 = egui::vec2(16.0, 44.0);
    /// Space kept between the window and the work area's edges.
    const GAP: f32 = 8.0;

    fn within(work: egui::Rect) -> Self {
        let room = work.size() - Self::FRAME - egui::Vec2::splat(2.0 * Self::GAP);
        let inner = Self::INNER.min(room).max(egui::vec2(320.0, 240.0));
        let min = Self::MIN.min(inner);
        let outer = inner + Self::FRAME;
        let position = egui::pos2(
            work.min.x + ((work.width() - outer.x) / 2.0).max(0.0),
            work.min.y + ((work.height() - outer.y) / 2.0).max(0.0),
        );
        Self {
            inner,
            min,
            position,
        }
    }
}

/// The primary monitor's work area in points, where the tray (and so this
/// window) opens.
#[cfg(windows)]
fn work_area() -> Option<egui::Rect> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{
        GetDC, GetDeviceCaps, GetMonitorInfoW, MonitorFromPoint, ReleaseDC, LOGPIXELSY,
        MONITORINFO, MONITOR_DEFAULTTOPRIMARY,
    };
    // SAFETY: plain queries; MONITORINFO carries its size; the screen DC is released.
    unsafe {
        let monitor = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
        let mut info: MONITORINFO = std::mem::zeroed();
        info.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if monitor.is_null() || GetMonitorInfoW(monitor, &mut info) == 0 {
            return None;
        }
        // Called before winit makes the process DPI aware, both values are at
        // 96 dpi; after, both are in pixels. Either way this gives points.
        let dc = GetDC(std::ptr::null_mut());
        let dpi = if dc.is_null() {
            96
        } else {
            let dpi = GetDeviceCaps(dc, LOGPIXELSY as i32);
            ReleaseDC(std::ptr::null_mut(), dc);
            dpi
        };
        let scale = if dpi > 0 { dpi as f32 / 96.0 } else { 1.0 };
        let r = info.rcWork;
        let rect = egui::Rect::from_min_max(
            egui::pos2(r.left as f32, r.top as f32) / scale,
            egui::pos2(r.right as f32, r.bottom as f32) / scale,
        );
        (rect.width() > 0.0 && rect.height() > 0.0).then_some(rect)
    }
}

/// Linux: GNOME and KDE place a new window inside the work area themselves;
/// a screen too short for the window is handled at the first frame
/// (`App::fit_screen`), since winit reports the monitor only once it is open.
#[cfg(not(windows))]
fn work_area() -> Option<egui::Rect> {
    None
}

/// egui's sizes are for dense tool panels; a settings window reads better a
/// step larger, nearer the desktop's own dialogs.
fn text_sizes(ctx: &egui::Context) {
    use egui::{FontFamily, FontId, TextStyle};
    let sizes = [
        (TextStyle::Heading, 24.0, FontFamily::Proportional),
        (TextStyle::Body, 17.0, FontFamily::Proportional),
        (TextStyle::Button, 17.0, FontFamily::Proportional),
        (TextStyle::Small, 14.5, FontFamily::Proportional),
        (TextStyle::Monospace, 15.5, FontFamily::Monospace),
    ];
    ctx.all_styles_mut(|style| {
        for (text_style, size, family) in sizes.clone() {
            style
                .text_styles
                .insert(text_style, FontId::new(size, family));
        }
        style.spacing.interact_size.y = 28.0;
        style.spacing.item_spacing.y = 8.0;
    });
}

/// Phonon's warm "ember" palette instead of egui's cold grey: the Mac app's
/// dark colours (macos/Sources/MainWindow.swift EmberTheme, ios/Shared/Theme.swift)
/// and the Android app's light counterparts (android/.../TestActivity.kt).
/// Body and help text meet WCAG AA (4.5:1) on every surface they sit on.
mod theme {
    use eframe::egui::{
        self, style::TextCursorStyle, Color32, CornerRadius, Margin, Shadow, Stroke, Theme,
    };

    pub struct Palette {
        /// The page background.
        pub window: Color32,
        /// The page list on the left.
        pub side: Color32,
        /// History cards, text fields.
        pub card: Color32,
        /// Buttons, drop-downs, check boxes.
        raised: Color32,
        /// A control's outline: 3:1 against the page (WCAG 1.4.11), so an
        /// unticked check box still shows.
        raised_border: Color32,
        hover: Color32,
        hover_border: Color32,
        pressed: Color32,
        /// Separators and card borders.
        pub line: Color32,
        ink: Color32,
        /// Button text.
        soft: Color32,
        /// Help text and other secondary text.
        mute: Color32,
        /// The Settings page's Models block: grey body-size text, darker than
        /// `mute` because its thin anti-aliased strokes read lighter than the colour.
        pub detail: Color32,
        pub ember: Color32,
        /// The selected page and other accent text.
        selected: Color32,
        selected_ink: Color32,
        error: Color32,
        pub warn: Color32,
        shadow: u8,
    }

    const fn hex(rgb: u32) -> Color32 {
        Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
    }

    pub const DARK: Palette = Palette {
        window: hex(0x12100E),
        side: hex(0x0F0D0B),
        card: hex(0x1A1512),
        raised: hex(0x231C17),
        raised_border: hex(0x6F6559),
        hover: hex(0x2A221C),
        hover_border: hex(0x4A2A16),
        pressed: hex(0x3A1E10),
        line: hex(0x2A221C),
        ink: hex(0xEEE6DC),
        soft: hex(0xCDBFB2),
        mute: hex(0x8F8377),
        detail: hex(0xB3A698),
        ember: hex(0xE8692C),
        selected: hex(0x2A1A10),
        selected_ink: hex(0xF08A4B),
        error: hex(0xF2766B),
        warn: hex(0xF2C14E),
        shadow: 110,
    };

    pub const LIGHT: Palette = Palette {
        window: hex(0xF7F3EE),
        side: hex(0xF0E9E2),
        card: hex(0xFFFFFF),
        raised: hex(0xEDE5DC),
        raised_border: hex(0x8F8174),
        hover: hex(0xE6DCD2),
        hover_border: hex(0xE3B79A),
        pressed: hex(0xF6D2BB),
        line: hex(0xE6DCD2),
        ink: hex(0x1E1914),
        soft: hex(0x3A3029),
        mute: hex(0x6B5F55),
        detail: hex(0x4F443B),
        ember: hex(0xD2561A),
        selected: hex(0xFBE5D6),
        selected_ink: hex(0x9A3A0C),
        error: hex(0xB3261E),
        warn: hex(0x8A5A00),
        shadow: 28,
    };

    pub fn of(dark: bool) -> &'static Palette {
        if dark {
            &DARK
        } else {
            &LIGHT
        }
    }

    fn visuals(p: &Palette, dark: bool) -> egui::Visuals {
        let mut v = if dark {
            egui::Visuals::dark()
        } else {
            egui::Visuals::light()
        };
        let radius = CornerRadius::same(8);
        let state = |fill: Color32, border: Color32, text: Color32, stroke_width: f32| {
            egui::style::WidgetVisuals {
                bg_fill: fill,
                weak_bg_fill: fill,
                bg_stroke: Stroke::new(stroke_width, border),
                corner_radius: radius,
                fg_stroke: Stroke::new(1.5, text),
                expansion: 0.0,
            }
        };
        v.widgets.noninteractive = state(p.window, p.line, p.ink, 1.0);
        v.widgets.inactive = state(p.raised, p.raised_border, p.soft, 1.0);
        v.widgets.hovered = state(p.hover, p.hover_border, p.ink, 1.0);
        v.widgets.active = state(p.pressed, p.ember, p.ink, 1.0);
        v.widgets.open = state(p.hover, p.hover_border, p.ink, 1.0);
        v.weak_text_color = Some(p.mute);
        v.selection.bg_fill = p.selected;
        v.selection.stroke = Stroke::new(1.0, p.selected_ink);
        v.hyperlink_color = p.selected_ink;
        v.faint_bg_color = p.card;
        v.extreme_bg_color = p.card;
        v.text_edit_bg_color = Some(p.card);
        v.code_bg_color = p.raised;
        v.warn_fg_color = p.warn;
        v.error_fg_color = p.error;
        v.window_fill = p.card;
        v.window_stroke = Stroke::new(1.0, p.line);
        v.window_corner_radius = CornerRadius::same(10);
        v.menu_corner_radius = CornerRadius::same(10);
        v.panel_fill = p.window;
        let shadow = Shadow {
            offset: [0, 6],
            blur: 18,
            spread: 0,
            color: Color32::from_black_alpha(p.shadow),
        };
        v.window_shadow = shadow;
        v.popup_shadow = shadow;
        v.text_cursor = TextCursorStyle {
            stroke: Stroke::new(2.0, p.ember),
            ..v.text_cursor
        };
        v
    }

    /// Both palettes, so the window follows the system theme as it switches.
    pub fn apply(ctx: &egui::Context) {
        ctx.set_visuals_of(Theme::Dark, visuals(&DARK, true));
        ctx.set_visuals_of(Theme::Light, visuals(&LIGHT, false));
        ctx.all_styles_mut(|style| {
            style.spacing.button_padding = egui::vec2(10.0, 4.0);
            style.spacing.item_spacing.x = 8.0;
            style.spacing.menu_margin = Margin::same(6);
        });
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// WCAG 2 contrast ratio.
        fn contrast(a: Color32, b: Color32) -> f32 {
            fn luminance(c: Color32) -> f32 {
                let channel = |v: u8| {
                    let v = v as f32 / 255.0;
                    if v <= 0.03928 {
                        v / 12.92
                    } else {
                        ((v + 0.055) / 1.055).powf(2.4)
                    }
                };
                0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
            }
            let (x, y) = (luminance(a), luminance(b));
            (x.max(y) + 0.05) / (x.min(y) + 0.05)
        }

        #[test]
        fn text_meets_wcag_aa_in_both_themes() {
            for p in [&DARK, &LIGHT] {
                for surface in [p.window, p.side, p.card] {
                    assert!(contrast(p.ink, surface) >= 7.0);
                    assert!(contrast(p.mute, surface) >= 4.5, "help text");
                    // 7:1 nominal so the anti-aliased glyphs still clear 4.5:1
                    assert!(contrast(p.detail, surface) >= 7.0, "the Models block");
                    assert!(
                        contrast(p.detail, surface) > contrast(p.mute, surface),
                        "the Models block stands out more than help text"
                    );
                    assert!(contrast(p.error, surface) >= 4.5, "error text");
                    assert!(contrast(p.raised_border, surface) >= 3.0, "control outline");
                }
                for surface in [p.raised, p.hover, p.pressed] {
                    assert!(contrast(p.soft, surface) >= 4.5, "button text");
                    assert!(contrast(p.ink, surface) >= 4.5, "button text");
                }
                assert!(
                    contrast(p.selected_ink, p.selected) >= 4.5,
                    "the selected page"
                );
                assert!(contrast(p.mute, p.raised) >= 4.5, "a disabled-looking hint");
                // the "Phonon" heading is large text: 3:1
                assert!(contrast(p.ember, p.side) >= 3.0);
            }
        }
    }
}

/// GNOME draws no title bar for a Wayland window that does not draw its own,
/// and winit's stand-in has no title. Under XWayland, GNOME draws its own
/// title bar, in the desktop's light or dark style. Other Wayland desktops (KDE)
/// decorate Wayland windows themselves, so they stay on Wayland.
#[cfg(target_os = "linux")]
fn prefer_x11_on_gnome() {
    let gnome = std::env::var("XDG_CURRENT_DESKTOP")
        .map(|desktop| desktop.to_ascii_uppercase().contains("GNOME"))
        .unwrap_or(false);
    if gnome && std::env::var_os("DISPLAY").is_some() {
        // one thread so far: nothing else reads the environment concurrently
        std::env::remove_var("WAYLAND_DISPLAY");
    }
}

#[cfg(windows)]
fn raise_existing() {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        FindWindowW, SetForegroundWindow, ShowWindow, SW_RESTORE,
    };
    let title: Vec<u16> = TITLE.encode_utf16().chain([0]).collect();
    // SAFETY: a NUL-terminated title; a null class matches any window class.
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
        if !hwnd.is_null() {
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        }
    }
}

#[cfg(not(windows))]
fn raise_existing() {}

/// The desktop's light or dark choice on Linux, through the XDG desktop portal
/// (GNOME, KDE and others), with GNOME's own key as a fallback. winit does not
/// report it on every desktop, so this asks directly and keeps asking, so a
/// switch in the desktop's settings reaches an open window.
#[cfg(target_os = "linux")]
mod linux_theme {
    use eframe::egui;
    use std::process::Command;

    fn output(program: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(program).args(args).output().ok()?;
        out.status
            .success()
            .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    }

    /// `Some(true)` for dark, `Some(false)` for light, `None` when nothing says.
    pub fn dark() -> Option<bool> {
        // org.freedesktop.appearance color-scheme: 0 no preference, 1 dark, 2 light
        if let Some(text) = output(
            "busctl",
            &[
                "--user",
                "call",
                "org.freedesktop.portal.Desktop",
                "/org/freedesktop/portal/desktop",
                "org.freedesktop.portal.Settings",
                "ReadOne",
                "ss",
                "org.freedesktop.appearance",
                "color-scheme",
            ],
        ) {
            match text.split_whitespace().last() {
                Some("1") => return Some(true),
                Some("2") => return Some(false),
                _ => {}
            }
        }
        let scheme = output(
            "gsettings",
            &["get", "org.gnome.desktop.interface", "color-scheme"],
        )?;
        Some(scheme.contains("dark"))
    }

    pub fn follow(ctx: &egui::Context) {
        let ctx = ctx.clone();
        let apply = move |dark: Option<bool>| match dark {
            Some(true) => ctx.set_theme(egui::ThemePreference::Dark),
            Some(false) => ctx.set_theme(egui::ThemePreference::Light),
            None => ctx.set_theme(egui::ThemePreference::System),
        };
        let first = dark();
        apply(first);
        std::thread::spawn(move || {
            let mut last = first;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                let now = dark();
                if now != last {
                    apply(now);
                    last = now;
                }
            }
        });
    }
}

/// How the window shows a time: "just now", "5 min ago", "3 days ago". Local
/// clock formatting would need the time zone database; relative times do not.
pub fn ago(then_ms: u64, now_ms: u64) -> String {
    let seconds = now_ms.saturating_sub(then_ms) / 1000;
    match seconds {
        0..=59 => "just now".into(),
        60..=3599 => format!("{} min ago", seconds / 60),
        3600..=86_399 => {
            let hours = seconds / 3600;
            format!("{hours} hour{} ago", if hours == 1 { "" } else { "s" })
        }
        _ => {
            let days = seconds / 86_400;
            format!("{days} day{} ago", if days == 1 { "" } else { "s" })
        }
    }
}

/// The label for a retention choice, as the Mac words it.
pub fn retention_label(days: u32) -> String {
    match days {
        0 => "Until I delete them".into(),
        days => format!("{days} days"),
    }
}

pub fn clipboard_label(rule: ClipboardAfterPaste) -> &'static str {
    match rule {
        ClipboardAfterPaste::Restore => "What you copied before",
        ClipboardAfterPaste::Dictation => "Your dictation",
    }
}

/// The History page's line while Keep history is off. Entries from before it
/// was turned off stay: retention runs only when a dictation is saved
/// (history.rs `append`) or when Keep recordings for changes, and neither a
/// dictation with history off nor turning it off deletes anything.
pub fn history_off_note(
    history_on: bool,
    has_entries: bool,
    retention_days: u32,
) -> Option<String> {
    if history_on {
        return None;
    }
    if !has_entries {
        return Some(
            "Keep history is off, so Phonon keeps nothing after it types. Turn it on in Settings."
                .into(),
        );
    }
    let stay = match retention_days {
        0 => "They stay until you clear them.".to_string(),
        days => format!(
            "They stay until you clear them: while history is off they do not expire after \
             {days} days."
        ),
    };
    Some(format!(
        "Keep history is off: new dictations are not saved. The ones below are from before. {stay}"
    ))
}

/// How many dictations the History page lists.
const HISTORY_SHOWN: usize = 200;

/// The newest recording, when it was written in the last few seconds: a
/// dictation in progress (Linux writes it as it records), which Clear must leave.
fn recording_in_progress(root: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(root.join(paths::RECORDINGS)).ok()?;
    entries
        .flatten()
        .filter_map(|entry| {
            let modified = entry.metadata().ok()?.modified().ok()?;
            let age = modified.elapsed().unwrap_or_default();
            (age < Duration::from_secs(10)).then(|| (modified, entry.path()))
        })
        .max_by_key(|(modified, _)| *modified)
        .map(|(_, path)| path)
}

struct App {
    root: PathBuf,
    page: Page,
    shortcut: String,
    clipboard: ClipboardAfterPaste,
    history_on: bool,
    retention: u32,
    login: bool,
    show_idle_capsule: bool,
    live_text: bool,
    sound_feedback: bool,
    target_snap: bool,
    background_audio: BackgroundAudio,
    meeting_mode: MeetingMode,
    meeting_rules: BTreeMap<String, MeetingRule>,
    writing_style: String,
    writing_modes_by_app: BTreeMap<String, String>,
    new_app_override: String,
    new_app_mode: String,
    compute: polish::Compute,
    engine: Option<String>,
    vulkan_gpu: Option<crate::polish::VulkanDevice>,
    vulkan_devices: Option<std::result::Result<Vec<crate::polish::VulkanDevice>, String>>,
    vulkan_scan: Option<
        std::sync::mpsc::Receiver<std::result::Result<Vec<crate::polish::VulkanDevice>, String>>,
    >,
    /// Newest first.
    history: Vec<Entry>,
    all_history_count: usize,
    all_words_count: usize,
    all_duration_s: f64,
    meetings: Vec<MeetingNote>,
    meeting_status: MeetingStatus,
    selected_meeting: Option<String>,
    history_watch: settings::Watch,
    settings_watch: settings::Watch,
    meeting_status_watch: settings::Watch,
    last_poll: Instant,
    confirm_clear: bool,
    /// The last message for the user, and whether it is an error.
    message: Option<(String, bool)>,
    /// The dictionary as on disk, its entries sorted by phrase.
    dictionary: dictionary::DictionaryFile,
    dictionary_watch: settings::Watch,
    /// The Dictionary page's input line: a word, or "from => to".
    new_entry: String,
    /// The window has been checked against the screen's height (Linux).
    #[cfg(not(windows))]
    fitted: bool,
    /// "Record key..." is waiting for the user's key.
    recording_shortcut: bool,
    recorder: shortcut::Recorder,
    /// Windows: the virtual keys down at the last frame, while recording.
    #[cfg(windows)]
    keys_down: Option<Box<[bool; 256]>>,
    /// Linux: the keyboards read directly while recording, when the udev rule allows it.
    #[cfg(not(windows))]
    key_capture: Option<crate::lx::hook::KeyCapture>,
}

/// What the Dictionary page's input line asks for: a word to spell as written,
/// or a replacement written "heard => written" (also "->").
#[derive(Debug, PartialEq, Eq)]
pub enum NewEntry {
    Word(String),
    Replacement(String, String),
}

pub fn parse_entry(text: &str) -> Option<NewEntry> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    for arrow in ["=>", "->", "\u{2192}"] {
        if let Some((from, to)) = text.split_once(arrow) {
            let (from, to) = (from.trim(), to.trim());
            if from.is_empty() || to.is_empty() {
                return None;
            }
            return Some(NewEntry::Replacement(from.into(), to.into()));
        }
    }
    Some(NewEntry::Word(text.into()))
}

impl App {
    /// A window on data root `root` before anything is read.
    fn blank(root: PathBuf, page: Page) -> Self {
        Self {
            root,
            page,
            shortcut: settings::DEFAULT_SHORTCUT.into(),
            clipboard: ClipboardAfterPaste::Dictation,
            history_on: true,
            retention: 0,
            login: false,
            show_idle_capsule: true,
            live_text: false,
            sound_feedback: false,
            target_snap: false,
            background_audio: BackgroundAudio::Lower,
            meeting_mode: MeetingMode::Rules,
            meeting_rules: BTreeMap::new(),
            writing_style: "app".into(),
            writing_modes_by_app: BTreeMap::new(),
            new_app_override: String::new(),
            new_app_mode: "prompt".into(),
            compute: polish::Compute::Auto,
            engine: None,
            vulkan_gpu: None,
            vulkan_devices: None,
            vulkan_scan: None,
            history: Vec::new(),
            all_history_count: 0,
            all_words_count: 0,
            all_duration_s: 0.0,
            meetings: Vec::new(),
            meeting_status: MeetingStatus::default(),
            selected_meeting: None,
            history_watch: settings::Watch::of(history::LOG_FILE),
            settings_watch: settings::Watch::of(settings::FILE),
            meeting_status_watch: settings::Watch::of(meetings::STATUS_FILE),
            last_poll: Instant::now(),
            confirm_clear: false,
            message: None,
            dictionary: dictionary::DictionaryFile::default(),
            dictionary_watch: settings::Watch::of(dictionary::FILE),
            new_entry: String::new(),
            #[cfg(not(windows))]
            fitted: false,
            recording_shortcut: false,
            recorder: shortcut::Recorder::default(),
            #[cfg(windows)]
            keys_down: None,
            #[cfg(not(windows))]
            key_capture: None,
        }
    }

    /// "Record key...": listen for the next key or chord.
    fn start_recording(&mut self) {
        self.recording_shortcut = true;
        self.recorder = shortcut::Recorder::default();
        self.message = Some((
            "Press the key or chord to dictate with. Esc cancels.".into(),
            false,
        ));
        #[cfg(windows)]
        {
            // what is down now (the mouse button that clicked here is never counted) stays out
            let mut down = Box::new([false; 256]);
            crate::win::hook::capture_key_state(&mut down);
            self.keys_down = Some(down);
        }
        #[cfg(not(windows))]
        {
            self.key_capture = crate::lx::hook::capture_keys();
        }
    }

    fn stop_recording(&mut self) {
        self.recording_shortcut = false;
        #[cfg(windows)]
        {
            self.keys_down = None;
        }
        #[cfg(not(windows))]
        {
            self.key_capture = None;
        }
    }

    /// The key events since the last frame, from the system where it can say (left and right
    /// modifiers, F13 to F24, keys egui does not name), else from egui.
    fn recorded_events(&mut self, ctx: &egui::Context) -> Vec<(shortcut::Key, bool)> {
        #[cfg(windows)]
        if let Some(before) = self.keys_down.as_mut() {
            let mut now = Box::new([false; 256]);
            crate::win::hook::capture_key_state(&mut now);
            let mut events = Vec::new();
            for vk in 0..256 {
                if now[vk] != before[vk] {
                    events.push((shortcut::Key::from_win_vk(vk as u32), now[vk]));
                }
            }
            *before = now;
            return events;
        }
        #[cfg(not(windows))]
        if let Some(capture) = &self.key_capture {
            return capture.events();
        }
        // egui: a plain key comes with the modifiers egui saw held, which some desktops report
        // without the modifier keys' own events, so they are replayed in front of it
        ctx.input(|input| {
            let mut events = Vec::new();
            for event in &input.events {
                let egui::Event::Key {
                    key,
                    physical_key,
                    pressed,
                    repeat: false,
                    modifiers,
                    ..
                } = event
                else {
                    continue;
                };
                // the key's place on the keyboard, as the hooks watch it, not what the layout types
                let key = &physical_key.unwrap_or(*key);
                let Some(found) = shortcut::Key::from_egui(*key) else {
                    continue;
                };
                if found.is_modifier() || !*pressed {
                    events.push((found, *pressed));
                    continue;
                }
                let mut mods = shortcut::Modifiers::NONE;
                for (held, bit) in [
                    (modifiers.ctrl, shortcut::Modifiers::CTRL),
                    (modifiers.alt, shortcut::Modifiers::ALT),
                    (modifiers.shift, shortcut::Modifiers::SHIFT),
                ] {
                    if held {
                        mods = mods | bit;
                    }
                }
                let Some(chord) = shortcut::Shortcut::from_egui_key(*key, mods) else {
                    continue;
                };
                for (bit, side) in [
                    (shortcut::Modifiers::CTRL, shortcut::Key::LeftCtrl),
                    (shortcut::Modifiers::ALT, shortcut::Key::LeftAlt),
                    (shortcut::Modifiers::SHIFT, shortcut::Key::LeftShift),
                ] {
                    if chord.mods.contains(bit) {
                        events.push((side, true));
                    }
                }
                events.push((chord.key, true));
            }
            events
        })
    }

    /// While recording: feed this frame's keys to the recorder, and save what it made of them.
    fn poll_recording(&mut self, ctx: &egui::Context) {
        if !self.recording_shortcut {
            return;
        }
        // keys arrive between frames, with no mouse movement to wake the window
        ctx.request_repaint();
        let events = self.recorded_events(ctx);
        // the recorded key is not also typed: Space or Enter would press the focused button
        // ("Record key..." again), Tab would move the focus
        ctx.input_mut(|input| {
            input
                .events
                .retain(|event| !matches!(event, egui::Event::Key { .. } | egui::Event::Text(_)))
        });
        for (key, down) in events {
            match self.recorder.key(key, down) {
                None => {}
                Some(shortcut::Recorded::Cancel) => {
                    self.stop_recording();
                    self.message = Some(("Kept the dictation key.".into(), false));
                    return;
                }
                Some(shortcut::Recorded::Done(found)) => {
                    self.stop_recording();
                    self.pick_shortcut(found);
                    return;
                }
            }
        }
    }

    /// Save a recorded shortcut, if this platform's reader can watch it.
    fn pick_shortcut(&mut self, found: shortcut::Shortcut) {
        #[cfg(windows)]
        let watchable = found.to_win_spec().is_some();
        #[cfg(not(windows))]
        let watchable = found.to_lx_spec().is_some();
        if !watchable {
            self.message = Some((
                format!("{} cannot be the dictation key here.", found.label()),
                true,
            ));
            return;
        }
        let name = found.canonical();
        self.shortcut = name.clone();
        match settings::set_in(&self.root, settings::SHORTCUT_MODE, name.into()) {
            Ok(()) => {
                self.message = Some((
                    format!(
                        "Dictation key: {}. Applies from the next dictation.",
                        found.label()
                    ),
                    false,
                ))
            }
            Err(error) => self.message = Some((format!("Could not save: {error:#}"), true)),
        }
    }

    /// Linux: shorten a window taller than the screen less the desktop's
    /// panels, once winit reports the monitor. Every page scrolls, so its last
    /// row stays reachable.
    #[cfg(not(windows))]
    fn fit_screen(&mut self, ctx: &egui::Context) {
        /// GNOME's top bar and dock, or KDE's panel, with room to spare.
        const PANELS: f32 = 80.0;
        if self.fitted {
            return;
        }
        let (monitor, inner) = ctx.input(|i| (i.viewport().monitor_size, i.viewport().inner_rect));
        let (Some(monitor), Some(inner)) = (monitor, inner) else {
            return;
        };
        self.fitted = true;
        let work = egui::Rect::from_min_size(egui::Pos2::ZERO, monitor - egui::vec2(0.0, PANELS));
        let fit = Fit::within(work);
        if inner.height() > fit.inner.y + 0.5 {
            ctx.send_viewport_cmd(egui::ViewportCommand::MinInnerSize(fit.min));
            ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(
                inner.width(),
                fit.inner.y,
            )));
        }
    }

    fn new(root: PathBuf, page: Page) -> Self {
        let mut app = Self::blank(root, page);
        app.login = autostart::enabled();
        app.reload_settings();
        app.reload_history();
        app.reload_dictionary();
        app.reload_meetings();
        app.refresh_vulkan_devices();
        app
    }

    fn refresh_vulkan_devices(&mut self) {
        let (send, receive) = std::sync::mpsc::channel();
        self.vulkan_scan = Some(receive);
        std::thread::spawn(move || {
            let result =
                crate::polish::available_vulkan_devices().map_err(|error| format!("{error:#}"));
            let _ = send.send(result);
        });
    }

    fn dictionary_path(&self) -> PathBuf {
        self.root.join(dictionary::FILE)
    }

    fn reload_dictionary(&mut self) {
        let mut file = dictionary::load_at(&self.dictionary_path());
        file.entries
            .sort_by_key(|entry| (entry.phrase.to_lowercase(), entry.replacement.clone()));
        self.dictionary = file;
    }

    /// Change the dictionary as it is on disk now (another window or a hand
    /// edit may have changed it), save, and show the result.
    fn edit_dictionary(
        &mut self,
        change: impl FnOnce(&mut dictionary::DictionaryFile) -> bool,
    ) -> bool {
        let path = self.dictionary_path();
        let mut file = dictionary::load_at(&path);
        if !change(&mut file) {
            return false;
        }
        match dictionary::save_at(&mut file, &path) {
            Ok(()) => {
                self.reload_dictionary();
                true
            }
            Err(error) => {
                self.message = Some((format!("Could not save the dictionary: {error:#}"), true));
                false
            }
        }
    }

    fn add_entry(&mut self) {
        let Some(entry) = parse_entry(&self.new_entry) else {
            self.message = Some((
                "Type a word, or a replacement as: heard => written".into(),
                true,
            ));
            return;
        };
        let added = match &entry {
            NewEntry::Word(word) => {
                let word = word.clone();
                self.edit_dictionary(|file| dictionary::add_word(file, &word))
            }
            NewEntry::Replacement(from, to) => {
                let (from, to) = (from.clone(), to.clone());
                self.edit_dictionary(|file| dictionary::add_replacement(file, &from, &to))
            }
        };
        if added {
            self.new_entry.clear();
            self.message = Some(("Added. Applies from the next dictation.".into(), false));
        } else if self.message.as_ref().is_none_or(|(_, error)| !error) {
            self.message = Some(("That is already in the dictionary.".into(), false));
        }
    }

    fn dictionary_page(&mut self, ui: &mut egui::Ui) {
        ui.heading("Dictionary");
        ui.label(
            egui::RichText::new(
                "Words Phonon should spell your way, and replacements: say one thing, get another.",
            )
            .weak(),
        );
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            let field = ui.add(
                egui::TextEdit::singleline(&mut self.new_entry)
                    .hint_text("Kubernetes   or   kates => k8s")
                    .desired_width((ui.available_width() - 84.0).max(160.0)),
            );
            let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if ui.button("Add").clicked() || enter {
                self.add_entry();
                field.request_focus();
            }
        });
        ui.add_space(6.0);
        if self.dictionary.entries.is_empty() {
            ui.label(egui::RichText::new("No words yet.").weak());
            return;
        }
        let mut removed = None;
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (index, entry) in self.dictionary.entries.iter().enumerate() {
                    ui.horizontal(|ui| {
                        match &entry.replacement {
                            Some(written) => {
                                ui.label(&entry.phrase);
                                // egui's bundled font has no arrow glyph
                                ui.label(egui::RichText::new("=>").weak());
                                ui.label(egui::RichText::new(written).strong());
                            }
                            None => {
                                ui.label(egui::RichText::new(&entry.phrase).strong());
                            }
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Remove").clicked() {
                                removed = Some(index);
                            }
                        });
                    });
                    ui.separator();
                }
            });
        if let Some(index) = removed {
            if let Some(entry) = self.dictionary.entries.get(index).cloned() {
                if self.edit_dictionary(|file| {
                    dictionary::remove(file, &entry.phrase, entry.replacement.as_deref())
                }) {
                    self.message = Some((format!("Removed {}.", entry.phrase), false));
                }
            }
        }
    }

    fn reload_settings(&mut self) {
        let s = Settings::load_in(&self.root);
        // any key or chord the hook accepts, by its canonical name; a typo reads as the default,
        // which is what the hook falls back to
        self.shortcut = s
            .shortcut()
            .and_then(|name| shortcut::Shortcut::parse(&name).ok())
            .map(|found| found.canonical())
            .unwrap_or_else(|| settings::DEFAULT_SHORTCUT.into());
        self.clipboard = s.clipboard_after_paste();
        self.history_on = s.local_history();
        self.retention = s.history_retention_days();
        self.show_idle_capsule = s.show_idle_capsule();
        self.live_text = s.live_text();
        self.sound_feedback = s.sound_feedback();
        self.target_snap = s.target_snap();
        self.background_audio = s.background_audio();
        self.meeting_mode = s.meeting_mode();
        self.meeting_rules = s.meeting_rules();
        self.writing_style = s.writing_style_choice().into();
        self.writing_modes_by_app = s.writing_modes_by_app();
        self.compute = s.compute();
        self.engine = settings::engine_status_in(&self.root);
        self.vulkan_gpu = s.vulkan_gpu();
    }

    fn reload_history(&mut self) {
        let mut entries = history::read_in(&self.root);
        entries.retain(|entry| !entry.final_text.trim().is_empty());
        self.all_history_count = entries.len();
        self.all_words_count = entries
            .iter()
            .map(|e| e.final_text.split_whitespace().count())
            .sum();
        self.all_duration_s = entries.iter().map(|e| e.duration_s).sum();
        entries.reverse();
        entries.truncate(HISTORY_SHOWN);
        self.history = entries;
    }

    fn reload_meetings(&mut self) {
        self.meetings = meetings::list_in(&self.root);
        self.meeting_status = meetings::read_status_in(&self.root);
        if self.selected_meeting.is_none() {
            self.selected_meeting = self.meetings.first().map(|m| m.meta.id.clone());
        }
    }

    /// Pick up changes made elsewhere (the tray menu, a new dictation) every second.
    fn poll(&mut self) {
        let interval = if self.meeting_status.recording || self.meeting_status.busy.is_some() {
            Duration::from_millis(500)
        } else {
            Duration::from_secs(1)
        };
        if self.last_poll.elapsed() < interval {
            return;
        }
        self.last_poll = Instant::now();
        if self.settings_watch.changed_in(&self.root) {
            self.reload_settings();
        }
        if self.history_watch.changed_in(&self.root) {
            self.reload_history();
        }
        if self.dictionary_watch.changed_in(&self.root) {
            self.reload_dictionary();
        }
        if self.meeting_status_watch.changed_in(&self.root) || self.page == Page::Notes {
            self.reload_meetings();
        }
    }

    fn save(&mut self, key: &str, value: serde_json::Value) {
        match settings::set_in(&self.root, key, value) {
            Ok(()) => {
                self.message = Some(("Saved. Applies from the next dictation.".into(), false))
            }
            Err(error) => self.message = Some((format!("Could not save: {error:#}"), true)),
        }
    }

    fn save_app_overrides(&mut self) {
        let mut obj = serde_json::Map::new();
        for (app, m) in &self.writing_modes_by_app {
            obj.insert(app.clone(), serde_json::Value::String(m.clone()));
        }
        self.save(
            settings::WRITING_MODES_BY_APP,
            serde_json::Value::Object(obj),
        );
    }

    fn general(&mut self, ui: &mut egui::Ui) {
        heading(ui, "Dictation");
        row_sized(
            ui,
            "Shortcut",
            "Hold it to dictate, or tap it to start and tap again to stop.",
            290.0,
            |ui, app: &mut Self| {
                // right to left: the button first, then the list beside it
                if app.recording_shortcut {
                    if ui.button("Cancel").clicked() {
                        app.stop_recording();
                        app.message = Some(("Kept the dictation key.".into(), false));
                    }
                    let ember = theme::of(ui.visuals().dark_mode).ember;
                    ui.label(
                        egui::RichText::new("Press any key\u{2026}")
                            .strong()
                            .color(ember),
                    );
                    return;
                }
                if ui
                    .button("Record key\u{2026}")
                    .on_hover_text("Press any key, or a chord such as Ctrl+Shift+D")
                    .clicked()
                {
                    app.start_recording();
                }
                let current = settings::shortcut_label(&app.shortcut);
                let custom = !settings::SHORTCUTS
                    .iter()
                    .any(|(name, _)| *name == app.shortcut);
                let mut picked = app.shortcut.clone();
                egui::ComboBox::from_id_salt("shortcut")
                    .selected_text(current.clone())
                    .width(120.0)
                    .show_ui(ui, |ui| {
                        for (name, label) in settings::SHORTCUTS {
                            ui.selectable_value(&mut picked, name.to_string(), *label);
                        }
                        if custom {
                            ui.selectable_value(&mut picked, app.shortcut.clone(), current);
                        }
                    });
                if picked != app.shortcut {
                    app.shortcut = picked.clone();
                    app.save(settings::SHORTCUT_MODE, picked.into());
                }
            },
            self,
        );
        row(
            ui,
            "After a paste, the clipboard holds",
            "Phonon pastes through the clipboard.",
            |ui, app: &mut Self| {
                let mut picked = app.clipboard;
                egui::ComboBox::from_id_salt("clipboard")
                    .selected_text(clipboard_label(app.clipboard))
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for rule in [ClipboardAfterPaste::Dictation, ClipboardAfterPaste::Restore] {
                            ui.selectable_value(&mut picked, rule, clipboard_label(rule));
                        }
                    });
                if picked != app.clipboard {
                    app.clipboard = picked;
                    app.save(settings::CLIPBOARD_AFTER_PASTE, picked.name().into());
                }
            },
            self,
        );

        heading(ui, "Floating Bar & Feedback");
        row(
            ui,
            "Show floating capsule at rest",
            "Keep the compact bottom-center ember pill visible between dictations.",
            |ui, app: &mut Self| {
                let mut on = app.show_idle_capsule;
                if ui.checkbox(&mut on, "").changed() {
                    app.show_idle_capsule = on;
                    app.save(settings::SHOW_IDLE_CAPSULE, on.into());
                }
            },
            self,
        );
        row(
            ui,
            "Live streaming text card",
            "Show interim recognized words above the capsule while holding your key.",
            |ui, app: &mut Self| {
                let mut on = app.live_text;
                if ui.checkbox(&mut on, "").changed() {
                    app.live_text = on;
                    app.save(settings::LIVE_TEXT, on.into());
                }
            },
            self,
        );
        row(
            ui,
            "Sound cues on start and stop",
            "Play the subtle rising and falling chimes when dictation starts and ends.",
            |ui, app: &mut Self| {
                let mut on = app.sound_feedback;
                if ui.checkbox(&mut on, "").changed() {
                    app.sound_feedback = on;
                    app.save(settings::SOUND_FEEDBACK, on.into());
                }
            },
            self,
        );
        row(
            ui,
            "TargetSnap ring",
            "Keep focus snapped to your editor when scrolling a browser view.",
            |ui, app: &mut Self| {
                let mut on = app.target_snap;
                if ui.checkbox(&mut on, "").changed() {
                    app.target_snap = on;
                    app.save(settings::TARGET_SNAP, on.into());
                }
            },
            self,
        );
        row(
            ui,
            "Background audio while dictating",
            "Smoothly lower or mute system audio on key-down and restore on release.",
            |ui, app: &mut Self| {
                let label = |b: BackgroundAudio| match b {
                    BackgroundAudio::Lower => "Lower it (-15 dB)",
                    BackgroundAudio::Mute => "Mute it",
                    BackgroundAudio::Off => "Leave it",
                };
                let mut picked = app.background_audio;
                egui::ComboBox::from_id_salt("background_audio")
                    .selected_text(label(app.background_audio))
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for b in [
                            BackgroundAudio::Lower,
                            BackgroundAudio::Mute,
                            BackgroundAudio::Off,
                        ] {
                            ui.selectable_value(&mut picked, b, label(b));
                        }
                    });
                if picked != app.background_audio {
                    app.background_audio = picked;
                    app.save(settings::BACKGROUND_AUDIO, picked.name().into());
                }
            },
            self,
        );
        row(
            ui,
            "Meeting detection",
            "Automatically offer to record calls (Zoom, Meet, Teams, Slack, Discord) with mic + system audio.",
            |ui, app: &mut Self| {
                let mut picked = app.meeting_mode;
                egui::ComboBox::from_id_salt("meeting_mode")
                    .selected_text(app.meeting_mode.label())
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for m in [
                            MeetingMode::Rules,
                            MeetingMode::EveryCall,
                            MeetingMode::Off,
                        ] {
                            ui.selectable_value(&mut picked, m, m.label());
                        }
                    });
                if picked != app.meeting_mode {
                    app.meeting_mode = picked;
                    app.save(settings::MEETING_MODE, picked.name().into());
                }
            },
            self,
        );

        heading(ui, "Writing Style");
        row(
            ui,
            "Default mode",
            "Follow focused app category automatically, or force one writing style everywhere.",
            |ui, app: &mut Self| {
                let label = |m: &str| -> &'static str {
                    match m {
                        "app" => "Follow focused app",
                        "minimal" => "Minimal",
                        "casual" => "Casual",
                        "formal" => "Formal",
                        "prompt" => "Prompt",
                        _ => "Follow focused app",
                    }
                };
                let mut picked = app.writing_style.clone();
                egui::ComboBox::from_id_salt("writing_style")
                    .selected_text(label(&app.writing_style))
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for choice in ["app", "minimal", "casual", "formal", "prompt"] {
                            ui.selectable_value(&mut picked, choice.to_string(), label(choice));
                        }
                    });
                if picked != app.writing_style {
                    app.writing_style = picked.clone();
                    app.save(settings::WRITING_STYLE, picked.into());
                }
            },
            self,
        );
        ui.add_space(4.0);
        ui.label(egui::RichText::new("Per-app writing modes").strong());
        ui.label(
            egui::RichText::new(
                "Override the writing mode for specific apps (matches WM_CLASS or executable).",
            )
            .weak()
            .small(),
        );
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.new_app_override)
                    .hint_text("ptyxis, discord, code, thunderbird...")
                    .desired_width(220.0),
            );
            egui::ComboBox::from_id_salt("new_app_mode")
                .selected_text(&self.new_app_mode)
                .width(100.0)
                .show_ui(ui, |ui| {
                    for m in mode::names() {
                        ui.selectable_value(&mut self.new_app_mode, m.to_string(), m);
                    }
                });
            if ui.button("Set override").clicked() {
                let key = mode::normalize_app_key(&self.new_app_override);
                if !key.is_empty() {
                    self.writing_modes_by_app
                        .insert(key, self.new_app_mode.clone());
                    self.new_app_override.clear();
                    self.save_app_overrides();
                }
            }
        });
        let mut remove_app: Option<String> = None;
        for (app_key, app_mode) in &self.writing_modes_by_app {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(app_key).strong());
                ui.label(egui::RichText::new("->").weak());
                ui.label(app_mode);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Remove").clicked() {
                        remove_app = Some(app_key.clone());
                    }
                });
            });
        }
        if let Some(k) = remove_app {
            self.writing_modes_by_app.remove(&k);
            self.save_app_overrides();
        }

        heading(ui, "History");
        row(
            ui,
            "Keep history",
            "Keep each recording and its text on this computer after it is typed.",
            |ui, app: &mut Self| {
                let mut on = app.history_on;
                if ui.checkbox(&mut on, "").changed() {
                    app.history_on = on;
                    app.save(settings::LOCAL_HISTORY, on.into());
                }
            },
            self,
        );
        row(
            ui,
            "Keep recordings for",
            "Older dictations and their recordings are deleted.",
            |ui, app: &mut Self| {
                let mut picked = app.retention;
                egui::ComboBox::from_id_salt("retention")
                    .selected_text(retention_label(app.retention))
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for days in settings::RETENTION_CHOICES {
                            ui.selectable_value(&mut picked, days, retention_label(days));
                        }
                    });
                if picked != app.retention {
                    app.retention = picked;
                    app.save(settings::HISTORY_RETENTION_DAYS, picked.into());
                    match history::prune_older_in(&app.root, picked, history::now_ms()) {
                        Ok(0) => {}
                        Ok(removed) => {
                            app.message =
                                Some((format!("Deleted {removed} older dictations."), false));
                            app.reload_history();
                        }
                        Err(error) => {
                            app.message = Some((format!("Could not delete: {error:#}"), true))
                        }
                    }
                }
            },
            self,
        );

        heading(ui, "System");
        row(
            ui,
            "Correction compute",
            "Applies when Phonon restarts.",
            |ui, app: &mut Self| {
                let mut picked = app.compute;
                egui::ComboBox::from_id_salt("compute")
                    .selected_text(picked.name())
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        for c in [
                            polish::Compute::Auto,
                            polish::Compute::Vulkan,
                            polish::Compute::Cuda,
                            polish::Compute::Cpu,
                        ] {
                            ui.selectable_value(&mut picked, c, c.name());
                        }
                    });
                if picked != app.compute {
                    app.compute = picked;
                    app.save(settings::COMPUTE, picked.name().into());
                }
            },
            self,
        );
        if let Some(scan) = &self.vulkan_scan {
            match scan.try_recv() {
                Ok(result) => {
                    self.vulkan_devices = Some(result);
                    self.vulkan_scan = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(Duration::from_millis(100));
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.vulkan_devices = Some(Err("GPU detection stopped. Try Refresh.".into()));
                    self.vulkan_scan = None;
                }
            }
        }
        row_sized(
            ui,
            "Vulkan GPU",
            "Used when correction runs on Vulkan. Restart Phonon to apply.",
            290.0,
            |ui, app: &mut Self| {
                if ui
                    .add_enabled(app.vulkan_scan.is_none(), egui::Button::new("Refresh"))
                    .clicked()
                {
                    app.refresh_vulkan_devices();
                }
                let devices = match &app.vulkan_devices {
                    Some(Ok(devices)) => devices.as_slice(),
                    _ => &[],
                };
                let resolved = app
                    .vulkan_gpu
                    .as_ref()
                    .and_then(|saved| crate::polish::resolve_vulkan_device(devices, saved).ok());
                let mut picked: Option<Option<crate::polish::VulkanDevice>> = None;
                egui::ComboBox::from_id_salt("vulkan_gpu")
                    .selected_text(app.vulkan_gpu.as_ref().map_or("Auto", |d| d.name.as_str()))
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(app.vulkan_gpu.is_none(), "Auto")
                            .clicked()
                        {
                            picked = Some(None);
                        }
                        for device in devices {
                            let label = format!("{} ({})", device.name, device.id);
                            if ui
                                .selectable_label(resolved == Some(device), label)
                                .clicked()
                            {
                                picked = Some(Some(device.clone()));
                            }
                        }
                    });
                if let Some(choice) = picked.filter(|c| c.as_ref() != app.vulkan_gpu.as_ref()) {
                    match settings::set_vulkan_gpu_in(&app.root, choice.as_ref()) {
                        Ok(()) => {
                            if let Some(device) = &choice {
                                eprintln!(
                                    "phonon: saved {} ({}) for Vulkan text correction. Restart to apply.",
                                    device.name, device.id
                                );
                            }
                            app.vulkan_gpu = choice;
                            app.message = Some((
                                "Saved. Restart Phonon to apply the Vulkan GPU setting.".into(),
                                false,
                            ));
                        }
                        Err(error) => {
                            app.message = Some((format!("Could not save: {error:#}"), true))
                        }
                    }
                }
            },
            self,
        );
        if self.vulkan_scan.is_some() {
            ui.label("Looking for Vulkan GPUs...");
        } else if let Some(result) = &self.vulkan_devices {
            match result {
                Ok(devices) if devices.is_empty() => {
                    ui.label("No Vulkan GPUs found. Check your Vulkan drivers, then Refresh.");
                }
                Err(error) => {
                    ui.label(error);
                }
                _ => {}
            }
        }
        row(
            ui,
            "Launch at login",
            "Start Phonon when you sign in.",
            |ui, app: &mut Self| {
                let mut on = app.login;
                if ui.checkbox(&mut on, "").changed() {
                    match autostart::set(on) {
                        Ok(()) => {
                            app.login = autostart::enabled();
                            app.message = Some((
                                if app.login {
                                    "Phonon starts when you sign in."
                                } else {
                                    "Phonon no longer starts when you sign in."
                                }
                                .into(),
                                false,
                            ));
                        }
                        Err(error) => {
                            app.message = Some((format!("Could not change it: {error:#}"), true))
                        }
                    }
                }
            },
            self,
        );
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Models").strong());
        // body-size grey text: thin glyphs render lighter than their colour, so
        // a darker grey than the small help text
        let detail = theme::of(ui.visuals().dark_mode).detail;
        ui.label(
            egui::RichText::new(format!(
                "{}\nSpeech model: {}\nCorrection model: {}",
                self.engine
                    .as_deref()
                    .unwrap_or("Phonon has not finished starting yet."),
                manifest::ASR_MODEL_ID,
                manifest::POLISH_MODEL_ID,
            ))
            .color(detail),
        );
        ui.label(
            egui::RichText::new(format!("Data folder: {}", self.root.display())).color(detail),
        );
    }

    fn home_page(&mut self, ui: &mut egui::Ui) {
        let palette = theme::of(ui.visuals().dark_mode);
        let card = egui::Frame::new()
            .fill(palette.card)
            .stroke(egui::Stroke::new(1.0, palette.line))
            .corner_radius(10)
            .inner_margin(egui::Margin::symmetric(14, 12));

        ui.horizontal(|ui| {
            ui.heading("Home");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "Hotkey: {}",
                        settings::shortcut_label(&self.shortcut)
                    ))
                    .color(palette.ember)
                    .strong(),
                );
            });
        });
        ui.add_space(6.0);

        let mins = self.all_duration_s / 60.0;
        let avg_wpm = if mins > 0.05 {
            (self.all_words_count as f64 / mins).round() as usize
        } else {
            0
        };
        // Rough typing savings vs ~45 wpm baseline
        let saved_mins = ((self.all_words_count as f64 / 45.0) - mins).max(0.0);

        ui.columns(4, |cols| {
            for (col, (label, val)) in cols.iter_mut().zip([
                ("Words dictated", format!("{}", self.all_words_count)),
                ("Dictations", format!("{}", self.all_history_count)),
                (
                    "Speed",
                    if avg_wpm > 0 {
                        format!("{avg_wpm} wpm")
                    } else {
                        "—".into()
                    },
                ),
                ("Time saved", format!("{saved_mins:.1} min")),
            ]) {
                card.show(col, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new(val)
                            .heading()
                            .strong()
                            .color(palette.ember),
                    );
                    ui.label(egui::RichText::new(label).weak().small());
                });
            }
        });
        ui.add_space(10.0);

        card.show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(egui::RichText::new("Engine & Desktop Integration").strong());
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(
                    self.engine
                        .as_deref()
                        .unwrap_or("Phonon daemon is starting up or not running."),
                )
                .color(palette.detail),
            );
            #[cfg(target_os = "linux")]
            if crate::lx::gnome_ext::is_gnome_wayland() {
                if crate::lx::gnome_ext::bridge_active() {
                    ui.label(
                        egui::RichText::new(
                            "GNOME Wayland bridge is active (per-app writing modes and TargetSnap enabled).",
                        )
                        .color(theme::DARK.ember)
                        .small(),
                    );
                } else {
                    ui.label(
                        egui::RichText::new(
                            "GNOME Wayland extension (phonon@phonon.sh) is installed; sign out and back in once to activate per-app Wayland window detection.",
                        )
                        .color(palette.warn)
                        .small(),
                    );
                }
            }
        });

        ui.add_space(12.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Recent Dictations").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("View all").clicked() {
                    self.page = Page::History;
                }
            });
        });
        ui.add_space(4.0);
        if self.history.is_empty() {
            ui.label(
                egui::RichText::new("Hold Right Ctrl (or tap to toggle) to start dictating.")
                    .weak(),
            );
        } else {
            let now = history::now_ms();
            for entry in self.history.iter().take(5) {
                card.show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        egui::RichText::new(format!(
                            "{}  ·  {:.0} s",
                            ago(entry.time_unix_ms, now),
                            entry.duration_s.max(1.0)
                        ))
                        .weak()
                        .small(),
                    );
                    ui.add(egui::Label::new(entry.final_text.trim()).wrap());
                });
                ui.add_space(4.0);
            }
        }
    }

    fn notes_page(&mut self, ui: &mut egui::Ui) {
        let palette = theme::of(ui.visuals().dark_mode);
        let card = egui::Frame::new()
            .fill(palette.card)
            .stroke(egui::Stroke::new(1.0, palette.line))
            .corner_radius(10)
            .inner_margin(egui::Margin::symmetric(12, 10));

        ui.horizontal(|ui| {
            ui.heading("Meeting Notes");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.meeting_status.recording {
                    if ui
                        .button(
                            egui::RichText::new("Stop Recording")
                                .color(ui.visuals().error_fg_color),
                        )
                        .clicked()
                    {
                        match meetings::send_command_in(&self.root, &MeetingCommand::Stop) {
                            Ok(()) => {
                                self.message = Some(("Stopping meeting recording…".into(), false));
                            }
                            Err(e) => {
                                self.message = Some((format!("Could not stop: {e:#}"), true));
                            }
                        }
                    }
                } else if ui.button("Start Meeting Recording").clicked() {
                    match meetings::send_command_in(&self.root, &MeetingCommand::Start) {
                        Ok(()) => {
                            self.message = Some((
                                "Starting meeting recording (mic + system audio)…".into(),
                                false,
                            ));
                        }
                        Err(e) => {
                            self.message = Some((format!("Could not start: {e:#}"), true));
                        }
                    }
                }
            });
        });

        if self.meeting_status.recording {
            let elapsed_s =
                history::now_ms().saturating_sub(self.meeting_status.started_unix_ms) / 1000;
            ui.label(
                egui::RichText::new(format!("Recording active ({} s)…", elapsed_s))
                    .color(palette.ember)
                    .strong(),
            );
        } else if let Some(busy) = &self.meeting_status.busy {
            ui.label(egui::RichText::new(format!("{busy}…")).color(palette.ember));
        }
        if let Some(err) = &self.meeting_status.last_error {
            ui.label(
                egui::RichText::new(err)
                    .color(ui.visuals().error_fg_color)
                    .small(),
            );
        }
        if !self.meeting_rules.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("App rules:").small().weak());
                let rules: Vec<(String, MeetingRule)> = self
                    .meeting_rules
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect();
                for (key, rule) in rules {
                    let badge = match rule {
                        MeetingRule::Always => "always",
                        MeetingRule::Never => "never",
                    };
                    if ui
                        .small_button(format!("{key}: {badge} ×"))
                        .on_hover_text("Remove rule")
                        .clicked()
                    {
                        let _ = settings::set_meeting_rule_in(&self.root, &key, None);
                        self.reload_settings();
                    }
                }
            });
        }
        ui.add_space(6.0);

        if self.meetings.is_empty() {
            ui.label(
                egui::RichText::new(
                    "No recorded meetings yet. Click Start Meeting Recording to capture offline audio, transcribe with Parakeet, and summarize locally.",
                )
                .weak(),
            );
            return;
        }

        let mut copy_text: Option<String> = None;
        let mut delete_id: Option<String> = None;
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let now = history::now_ms();
                for note in &self.meetings {
                    let is_selected =
                        self.selected_meeting.as_deref() == Some(note.meta.id.as_str());
                    card.show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            if ui
                                .selectable_label(
                                    is_selected,
                                    egui::RichText::new(&note.meta.title).strong(),
                                )
                                .clicked()
                            {
                                self.selected_meeting = Some(note.meta.id.clone());
                            }
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} · {:.0} s · {}",
                                    ago(note.meta.created_unix_ms, now),
                                    note.meta.duration_s,
                                    note.meta.status
                                ))
                                .weak()
                                .small(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Delete").clicked() {
                                        delete_id = Some(note.meta.id.clone());
                                    }
                                    if note.summary.is_some()
                                        && ui.small_button("Copy Notes").clicked()
                                    {
                                        copy_text = note.summary.clone();
                                    }
                                    if note.transcript.is_some()
                                        && ui.small_button("Summarize").clicked()
                                    {
                                        let _ = meetings::send_command_in(
                                            &self.root,
                                            &MeetingCommand::Summarize {
                                                id: note.meta.id.clone(),
                                            },
                                        );
                                    }
                                    if note.has_audio && ui.small_button("Transcribe").clicked() {
                                        let _ = meetings::send_command_in(
                                            &self.root,
                                            &MeetingCommand::Transcribe {
                                                id: note.meta.id.clone(),
                                            },
                                        );
                                    }
                                },
                            );
                        });
                        if is_selected {
                            if let Some(summary) = &note.summary {
                                ui.add_space(6.0);
                                ui.label(
                                    egui::RichText::new("Notes").strong().color(palette.ember),
                                );
                                ui.add(egui::Label::new(summary.trim()).wrap());
                            }
                            if let Some(transcript) = &note.transcript {
                                ui.add_space(6.0);
                                ui.label(egui::RichText::new("Transcript").strong());
                                ui.add(egui::Label::new(transcript.trim()).wrap());
                            }
                        }
                    });
                    ui.add_space(4.0);
                }
            });
        if let Some(text) = copy_text {
            self.message = Some(match copy(ui.ctx(), text) {
                Ok(()) => ("Copied meeting notes to the clipboard.".into(), false),
                Err(error) => (format!("Could not copy: {error:#}"), true),
            });
        }
        if let Some(id) = delete_id {
            if let Err(e) = meetings::delete_in(&self.root, &id) {
                self.message = Some((format!("Could not delete: {e:#}"), true));
            } else {
                if self.selected_meeting.as_deref() == Some(id.as_str()) {
                    self.selected_meeting = None;
                }
                self.reload_meetings();
            }
        }
    }

    fn history_page(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Recent dictations");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.confirm_clear {
                    if ui.button("Cancel").clicked() {
                        self.confirm_clear = false;
                    }
                    if ui
                        .button(
                            egui::RichText::new("Delete everything")
                                .color(ui.visuals().error_fg_color),
                        )
                        .clicked()
                    {
                        self.confirm_clear = false;
                        let keep = recording_in_progress(&self.root);
                        match history::clear_in(&self.root, keep.as_deref()) {
                            Ok(removed) => {
                                self.message = Some((
                                    format!(
                                        "Removed the history and {removed} recording{}.",
                                        if removed == 1 { "" } else { "s" }
                                    ),
                                    false,
                                ));
                                self.reload_history();
                            }
                            Err(error) => {
                                self.message = Some((format!("Could not clear: {error:#}"), true))
                            }
                        }
                    }
                } else if ui
                    .add_enabled(!self.history.is_empty(), egui::Button::new("Clear all"))
                    .clicked()
                {
                    self.confirm_clear = true;
                }
            });
        });
        if self.confirm_clear {
            ui.label("Delete every dictation and recording Phonon kept? This cannot be undone.");
        }
        ui.add_space(4.0);
        if let Some(note) =
            history_off_note(self.history_on, !self.history.is_empty(), self.retention)
        {
            ui.label(egui::RichText::new(note).weak());
        }
        if self.history.is_empty() {
            ui.label(egui::RichText::new("Nothing yet.").weak());
            return;
        }
        let now = history::now_ms();
        let mut copied = None;
        let palette = theme::of(ui.visuals().dark_mode);
        let card = egui::Frame::new()
            .fill(palette.card)
            .stroke(egui::Stroke::new(1.0, palette.line))
            .corner_radius(10)
            .inner_margin(egui::Margin::symmetric(12, 8));
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (index, entry) in self.history.iter().enumerate() {
                    card.show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}  \u{b7}  {:.0} s",
                                    ago(entry.time_unix_ms, now),
                                    entry.duration_s.max(1.0)
                                ))
                                .weak()
                                .small(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Copy").clicked() {
                                        copied = Some(index);
                                    }
                                },
                            );
                        });
                        ui.add(egui::Label::new(entry.final_text.trim()).wrap());
                    });
                    ui.add_space(4.0);
                }
            });
        if let Some(index) = copied {
            if let Some(entry) = self.history.get(index) {
                let text = entry.final_text.trim().to_string();
                self.message = Some(match copy(ui.ctx(), text) {
                    Ok(()) => ("Copied to the clipboard.".into(), false),
                    Err(error) => (format!("Could not copy: {error:#}"), true),
                });
            }
        }
    }
}

/// Put `text` on the system clipboard. Windows: egui's clipboard (the system
/// keeps the text after the window closes). Linux: arboard, as the tray app
/// does; it serves the text while the window is open, and GNOME and KDE keep
/// it after that.
#[cfg(windows)]
fn copy(ctx: &egui::Context, text: String) -> Result<()> {
    ctx.copy_text(text);
    Ok(())
}

#[cfg(target_os = "linux")]
fn copy(_ctx: &egui::Context, text: String) -> Result<()> {
    use std::sync::{Mutex, OnceLock};
    static CLIPBOARD: OnceLock<Mutex<Option<arboard::Clipboard>>> = OnceLock::new();
    let slot = CLIPBOARD.get_or_init(|| Mutex::new(arboard::Clipboard::new().ok()));
    let mut guard = slot
        .lock()
        .map_err(|_| anyhow!("clipboard lock poisoned"))?;
    let clipboard = guard
        .as_mut()
        .ok_or_else(|| anyhow!("no clipboard on this desktop"))?;
    clipboard
        .set_text(text)
        .map_err(|error| anyhow!("set the clipboard: {error}"))
}

fn heading(ui: &mut egui::Ui, text: &str) {
    ui.add_space(10.0);
    ui.label(egui::RichText::new(text).strong().size(18.0));
    ui.separator();
}

/// One setting: title and help on the left, the control on the right.
fn row(
    ui: &mut egui::Ui,
    title: &str,
    help: &str,
    control: impl FnOnce(&mut egui::Ui, &mut App),
    app: &mut App,
) {
    row_sized(ui, title, help, 230.0, control, app)
}

/// `row` with `width` points kept for the control (the Shortcut row's list and button).
fn row_sized(
    ui: &mut egui::Ui,
    title: &str,
    help: &str,
    width: f32,
    control: impl FnOnce(&mut egui::Ui, &mut App),
    app: &mut App,
) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_width((ui.available_width() - width).max(200.0));
            ui.label(title);
            ui.label(egui::RichText::new(help).weak().small());
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            control(ui, app)
        });
    });
    ui.add_space(6.0);
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll();
        self.poll_recording(ui.ctx());
        #[cfg(not(windows))]
        self.fit_screen(ui.ctx());
        // poll for outside changes even when the mouse is still
        ui.ctx().request_repaint_after(Duration::from_secs(1));
        let palette = theme::of(ui.visuals().dark_mode);
        egui::Panel::left("pages")
            .resizable(false)
            .exact_size(176.0)
            .frame(
                egui::Frame::side_top_panel(ui.style())
                    .fill(palette.side)
                    .inner_margin(egui::Margin::symmetric(10, 0)),
            )
            .show(ui, |ui| {
                ui.add_space(14.0);
                ui.label(
                    egui::RichText::new("Phonon")
                        .heading()
                        .strong()
                        .color(palette.ember),
                );
                ui.add_space(10.0);
                // page rows are filled, not outlined, as in the Mac's sidebar
                let widgets = &mut ui.visuals_mut().widgets;
                widgets.inactive.bg_stroke = egui::Stroke::NONE;
                widgets.hovered.bg_stroke = egui::Stroke::NONE;
                widgets.active.bg_stroke = egui::Stroke::NONE;
                for (page, label) in [
                    (Page::Home, "Home"),
                    (Page::Notes, "Notes"),
                    (Page::History, "History"),
                    (Page::Dictionary, "Dictionary"),
                    (Page::General, "Settings"),
                ] {
                    // the whole row is the target, text on the left, as the Mac's sidebar
                    let item =
                        egui::Button::selectable(self.page == page, (label, egui::Atom::grow()))
                            .min_size(egui::vec2(ui.available_width(), 36.0));
                    if ui.add(item).clicked() {
                        self.page = page;
                        self.confirm_clear = false;
                    }
                }
            });
        egui::Panel::bottom("message")
            .show_separator_line(false)
            .frame(
                egui::Frame::side_top_panel(ui.style())
                    .fill(palette.window)
                    .inner_margin(egui::Margin {
                        left: 18,
                        right: 18,
                        top: 4,
                        bottom: 6,
                    }),
            )
            .show(ui, |ui| {
                let (text, error) = self
                    .message
                    .clone()
                    .unwrap_or_else(|| (String::new(), false));
                let text = egui::RichText::new(text).small();
                ui.label(if error {
                    text.color(ui.visuals().error_fg_color)
                } else {
                    text.weak()
                });
            });
        egui::CentralPanel::default()
            .frame(
                egui::Frame::central_panel(ui.style())
                    .fill(palette.window)
                    .inner_margin(egui::Margin {
                        left: 18,
                        right: 18,
                        top: 12,
                        bottom: 4,
                    }),
            )
            .show(ui, |ui| match self.page {
                Page::Home => {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.home_page(ui));
                }
                Page::Notes => self.notes_page(ui),
                Page::General => {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| self.general(ui));
                }
                Page::History => self.history_page(ui),
                Page::Dictionary => self.dictionary_page(ui),
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_read_as_ago() {
        let now = 10 * 86_400_000;
        assert_eq!(ago(now - 5_000, now), "just now");
        assert_eq!(ago(now - 120_000, now), "2 min ago");
        assert_eq!(ago(now - 3_600_000, now), "1 hour ago");
        assert_eq!(ago(now - 3 * 86_400_000, now), "3 days ago");
        assert_eq!(
            ago(now + 5_000, now),
            "just now",
            "a clock step back is not negative"
        );
    }

    #[test]
    fn labels_match_the_mac() {
        assert_eq!(retention_label(0), "Until I delete them");
        assert_eq!(retention_label(30), "30 days");
        assert_eq!(
            clipboard_label(ClipboardAfterPaste::Restore),
            "What you copied before"
        );
        assert_eq!(
            clipboard_label(ClipboardAfterPaste::Dictation),
            "Your dictation"
        );
        assert_eq!(Page::parse("History"), Some(Page::History));
        assert_eq!(Page::parse("nope"), None);
    }

    /// Each row the window writes is what the engine then reads.
    #[test]
    fn each_row_reaches_the_engine() {
        let root = std::env::temp_dir().join(format!("phonon-window-rows-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut app = App::blank(root.clone(), Page::General);
        app.save(settings::SHORTCUT_MODE, "f13".into());
        app.save(
            settings::CLIPBOARD_AFTER_PASTE,
            ClipboardAfterPaste::Dictation.name().into(),
        );
        app.save(settings::LOCAL_HISTORY, true.into());
        app.save(settings::HISTORY_RETENTION_DAYS, 7.into());
        assert_eq!(app.message.as_ref().map(|m| m.1), Some(false));
        let s = Settings::load_in(&root);
        // the key the hook installs
        assert_eq!(s.shortcut().as_deref(), Some("f13"));
        // history on, and the retention the next append applies
        assert!(history::enabled_in(&root));
        assert_eq!(s.history_retention_days(), 7);
        // the clipboard rule: nothing is restored, the dictation stays
        assert_eq!(
            s.clipboard_after_paste().to_restore(Some("before".into())),
            None
        );
        app.reload_settings();
        assert_eq!(app.shortcut, "f13");
        assert!(app.history_on);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The whole window, title bar included, sits inside the work area.
    #[test]
    fn the_window_fits_the_work_area() {
        let inside = |work: egui::Rect| {
            let fit = Fit::within(work);
            let outer = egui::Rect::from_min_size(fit.position, fit.inner + Fit::FRAME);
            assert!(work.contains_rect(outer), "{work:?}: {outer:?}");
            assert!(fit.min.x <= fit.inner.x && fit.min.y <= fit.inner.y);
            fit
        };
        // 1280x800 less a 48-point taskbar: full size, centred, clear of the taskbar
        let fit = inside(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280.0, 752.0),
        ));
        assert_eq!(fit.inner, Fit::INNER);
        // 1366x768 at 125%: 1093x614 points less the taskbar; shorter, still above the minimum
        let fit = inside(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1093.0, 566.0),
        ));
        assert!(fit.inner.y < Fit::INNER.y && fit.inner.y >= 480.0);
        // a taskbar on the left or top moves the work area's origin
        inside(egui::Rect::from_min_max(
            egui::pos2(62.0, 0.0),
            egui::pos2(1280.0, 800.0),
        ));
        inside(egui::Rect::from_min_max(
            egui::pos2(0.0, 48.0),
            egui::pos2(1024.0, 600.0),
        ));
        // a large screen keeps the designed size
        assert_eq!(
            inside(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(2560.0, 1400.0)
            ))
            .inner,
            Fit::INNER
        );
    }

    /// With history off, the History page says old entries are from before and
    /// stay; retention does not run while it is off.
    #[test]
    fn the_history_page_tells_the_truth_when_history_is_off() {
        assert_eq!(history_off_note(true, true, 30), None);
        let empty = history_off_note(false, false, 30).unwrap();
        assert!(empty.contains("keeps nothing after it types"));
        let kept = history_off_note(false, true, 0).unwrap();
        assert!(kept.contains("new dictations are not saved"));
        assert!(kept.contains("from before"));
        assert!(!kept.contains("keeps nothing"));
        assert!(history_off_note(false, true, 30)
            .unwrap()
            .contains("do not expire after 30 days"));
        // the code that note describes: an off switch and time do not prune
        let root = std::env::temp_dir().join(format!("phonon-window-off-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let old = history::Entry::new(1_000, 2.0, "raw", "an old line", Path::new("a.wav"));
        history::append_in(&root, &old, 100).unwrap();
        settings::set_in(&root, settings::HISTORY_RETENTION_DAYS, 7.into()).unwrap();
        settings::set_in(&root, settings::LOCAL_HISTORY, false.into()).unwrap();
        let mut app = App::blank(root.clone(), Page::History);
        app.reload_settings();
        app.reload_history();
        assert!(!app.history_on);
        assert_eq!(app.history.len(), 1, "turning history off removes nothing");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_window_icon_decodes() {
        let icon =
            eframe::icon_data::from_png_bytes(include_bytes!("../linux/icons/phonon-128.png"))
                .unwrap();
        assert_eq!((icon.width, icon.height), (128, 128));
    }

    #[test]
    fn the_input_line_reads_words_and_replacements() {
        assert_eq!(
            parse_entry("  Kubernetes "),
            Some(NewEntry::Word("Kubernetes".into()))
        );
        assert_eq!(
            parse_entry("kates => k8s"),
            Some(NewEntry::Replacement("kates".into(), "k8s".into()))
        );
        assert_eq!(
            parse_entry("pee are -> PR"),
            Some(NewEntry::Replacement("pee are".into(), "PR".into()))
        );
        assert_eq!(parse_entry(""), None);
        assert_eq!(parse_entry("=> k8s"), None);
        assert_eq!(parse_entry("kates =>"), None);
    }

    /// The Dictionary page writes the Mac-format dictionary.json the engine reads.
    #[test]
    fn the_dictionary_page_adds_and_removes_in_the_engines_file() {
        let root = std::env::temp_dir().join(format!("phonon-window-dict-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut app = App::blank(root.clone(), Page::Dictionary);
        app.new_entry = "Kubernetes".into();
        app.add_entry();
        assert!(app.new_entry.is_empty(), "the line clears after an add");
        app.new_entry = "kates => k8s".into();
        app.add_entry();
        app.new_entry = "kubernetes".into();
        app.add_entry();
        assert_eq!(
            app.message.as_ref().map(|m| m.0.as_str()),
            Some("That is already in the dictionary.")
        );
        let engine = dictionary::load_at(&root.join(dictionary::FILE));
        assert_eq!(engine.entries.len(), 2);
        assert!(engine
            .entries
            .iter()
            .any(|e| e.phrase == "kates" && e.replacement.as_deref() == Some("k8s")));
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(dictionary::FILE)).unwrap())
                .unwrap();
        assert!(raw.get("schema_version").is_some());
        assert!(raw["entries"][0].get("spoken_forms").is_some());
        assert!(app.edit_dictionary(|file| dictionary::remove(file, "Kubernetes", None)));
        assert_eq!(app.dictionary.entries.len(), 1);
        assert_eq!(
            dictionary::load_at(&root.join(dictionary::FILE))
                .entries
                .len(),
            1
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
