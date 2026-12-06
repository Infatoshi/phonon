//! Floating bottom-center ember capsule, live streaming text card, and TargetSnap ring on Linux.
//!
//! Renders borderless, focus-free, click-through (`XFixes` empty input region) 32-bit ARGB
//! `override_redirect` X11/XWayland overlays driven by `indicator::look`, `snap::bead_frame`,
//! and live partial ASR drafts. All X11/XFixes/Cairo/Pango libraries are loaded dynamically at
//! runtime via `libloading` so headless servers or minimal builds never fail to link or start.

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CString};
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use libloading::Library;

use crate::indicator::{self, Look, Stage, BASE};
use crate::settings::Settings;
use crate::snap::{self, BeadFrame, RectF, ScreenRect};

/// Logical pixel constants aligned with `macos/Sources/PhononBar.swift` and `LiveText.swift`.
const BOTTOM_INSET_LOGICAL: f32 = 14.0;
const CAPSULE_BUF_W_LOGICAL: f32 = 98.0;
const CAPSULE_BUF_H_LOGICAL: f32 = 30.0;
const LIVE_CARD_WIDTH_LOGICAL: f32 = 520.0;
const LIVE_CARD_GAP_LOGICAL: f32 = 10.0;
const LIVE_CARD_MAX_LINES: usize = 5;
const LIVE_FONT_SIZE_PT: f32 = 17.0;
const LIVE_PAD_H_LOGICAL: f32 = 11.0;
const LIVE_PAD_V_LOGICAL: f32 = 8.0;
const LIVE_CORNER_LOGICAL: f32 = 10.0;
const LIVE_DOT_SIZE_LOGICAL: f32 = 6.0;
const LIVE_HOLD_AFTER_FINISH: Duration = Duration::from_millis(320);

const EMBER_R: f32 = BASE[0] / 255.0;
const EMBER_G: f32 = BASE[1] / 255.0;
const EMBER_B: f32 = BASE[2] / 255.0;
const GLOW_R: f32 = 0.55;
const GLOW_G: f32 = 0.16;
const GLOW_B: f32 = 0.04;
const CAPSULE_SHADOW_PAD_LOGICAL: f32 = 5.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrimaryMonitor {
    /// Bounding rectangle in X11 pixel coordinates (as XRandR reports).
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    /// X11 pixels per logical UI point (e.g. `2.0` under GNOME XWayland fractional scaling).
    pub scale: f32,
}

impl Default for PrimaryMonitor {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
            scale: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct SharedState {
    stage: Option<Stage>,
    stage_since: Instant,
    level: f32,
    reduced_motion: bool,
    show_idle: bool,
    live_enabled: bool,
    meeting_recording: bool,
    live_text: String,
    live_clear_at: Option<Instant>,
    snap_rect: Option<ScreenRect>,
    snap_started: Instant,
    settings_dirty: bool,
    wake_seq: u64,
}

impl Default for SharedState {
    fn default() -> Self {
        let s = Settings::load();
        Self {
            stage: None,
            stage_since: Instant::now(),
            level: 0.0,
            reduced_motion: false,
            show_idle: s.show_idle_capsule(),
            live_enabled: s.live_text(),
            meeting_recording: false,
            live_text: String::new(),
            live_clear_at: None,
            snap_rect: None,
            snap_started: Instant::now(),
            settings_dirty: false,
            wake_seq: 0,
        }
    }
}

struct OverlayHub {
    state: Mutex<SharedState>,
    cvar: Condvar,
}

static HUB: OnceLock<Arc<OverlayHub>> = OnceLock::new();
static THREAD_STARTED: OnceLock<()> = OnceLock::new();

fn hub() -> Arc<OverlayHub> {
    HUB.get_or_init(|| {
        Arc::new(OverlayHub {
            state: Mutex::new(SharedState::default()),
            cvar: Condvar::new(),
        })
    })
    .clone()
}

fn wake_with(update: impl FnOnce(&mut SharedState)) {
    ensure_started();
    let h = hub();
    if let Ok(mut s) = h.state.lock() {
        update(&mut s);
        s.wake_seq = s.wake_seq.wrapping_add(1);
        h.cvar.notify_one();
    };
}

/// Start the background overlay renderer if X11/XWayland is available. Safe to call multiple times.
pub fn ensure_started() {
    THREAD_STARTED.get_or_init(|| {
        if std::env::var_os("DISPLAY").is_none() {
            return;
        }
        let h = hub();
        std::thread::Builder::new()
            .name("phonon-overlay".into())
            .spawn(move || run_loop(h))
            .ok();
    });
}

/// Refresh cached settings toggles (`show_idle_capsule`, `live_text`).
pub fn follow_settings() {
    let settings = Settings::load();
    wake_with(|s| {
        s.show_idle = settings.show_idle_capsule();
        s.live_enabled = settings.live_text();
        s.settings_dirty = true;
    });
}

pub fn set_reduced_motion(reduced: bool) {
    wake_with(|s| s.reduced_motion = reduced);
}

pub fn set_stage(stage: Option<Stage>) {
    wake_with(|s| {
        s.stage = stage;
        s.stage_since = Instant::now();
        if stage == Some(Stage::Listening) {
            s.live_clear_at = None;
        }
    });
}

pub fn set_level(level: f32) {
    let h = hub();
    if let Ok(mut s) = h.state.lock() {
        s.level = level.clamp(0.0, 1.0);
        if s.stage == Some(Stage::Listening) || !s.live_text.is_empty() {
            s.wake_seq = s.wake_seq.wrapping_add(1);
            h.cvar.notify_one();
        }
    };
}

pub fn set_live_text(text: &str) {
    let cleaned = compact_live_text(text);
    wake_with(|s| {
        s.live_text = cleaned;
        s.live_clear_at = None;
    });
}

pub fn finish_live_text(final_text: Option<&str>) {
    wake_with(|s| {
        if let Some(t) = final_text.map(compact_live_text).filter(|t| !t.is_empty()) {
            s.live_text = t;
            s.live_clear_at = Some(Instant::now() + LIVE_HOLD_AFTER_FINISH);
        } else {
            s.live_text.clear();
            s.live_clear_at = None;
        }
    });
}

pub fn clear_live_text() {
    wake_with(|s| {
        s.live_text.clear();
        s.live_clear_at = None;
    });
}

pub fn set_meeting_recording(recording: bool) {
    wake_with(|s| s.meeting_recording = recording);
}

pub fn show_snap_ring(rect: ScreenRect) {
    wake_with(|s| {
        if s.snap_rect != Some(rect) {
            s.snap_started = Instant::now();
        }
        s.snap_rect = Some(rect);
    });
}

pub fn hide_snap_ring() {
    wake_with(|s| {
        s.snap_rect = None;
    });
}

/// Keep live partial text compact so rapid updates stay legible inside the card.
pub fn compact_live_text(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Target capsule logical size `(width, height)`, matching `PhononBar.shellSize`.
pub fn target_shell_size(stage: Option<Stage>, energy: f32, meeting_recording: bool) -> (f32, f32) {
    let idle = if meeting_recording {
        (46.0, 12.0)
    } else {
        (40.0, 8.0)
    };
    match stage {
        None | Some(Stage::Dropped { .. }) => idle,
        Some(Stage::Listening) => (66.0 + 14.0 * energy, 13.0 + 3.0 * energy),
        Some(Stage::Processing) => (38.0 + 10.0 * energy, 10.0 + 3.0 * energy),
    }
}

/// Compute bottom-center X11 overlay rectangle for the fixed capsule backing window.
/// Positions the capsule pill itself `BOTTOM_INSET_LOGICAL` (14 pt) above the screen bottom.
pub fn capsule_window_rect(mon: PrimaryMonitor) -> (i32, i32, u32, u32) {
    let w = (CAPSULE_BUF_W_LOGICAL * mon.scale).round().max(32.0) as i32;
    let h = (CAPSULE_BUF_H_LOGICAL * mon.scale).round().max(16.0) as i32;
    let inset = (BOTTOM_INSET_LOGICAL * mon.scale).round() as i32;
    let shadow_pad = (CAPSULE_SHADOW_PAD_LOGICAL * mon.scale).round() as i32;
    let x = mon.x + (mon.width - w) / 2;
    let y = mon.y + mon.height - inset - h + shadow_pad;
    (x, y, w as u32, h as u32)
}

/// Compute X11 window rectangle for the live streaming text card above the capsule.
pub fn live_card_window_rect(mon: PrimaryMonitor, card_h_px: i32) -> (i32, i32, u32, u32) {
    let w = (LIVE_CARD_WIDTH_LOGICAL * mon.scale).round().max(120.0) as i32;
    let (_, cap_y, _, _) = capsule_window_rect(mon);
    let gap = (LIVE_CARD_GAP_LOGICAL * mon.scale).round() as i32;
    let x = mon.x + (mon.width - w) / 2;
    let y = (cap_y - gap - card_h_px).max(mon.y + 8);
    (x, y, w as u32, card_h_px.max(24) as u32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutputRect {
    primary: bool,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

/// Parse all connected outputs from `xrandr --query`.
fn parse_xrandr_outputs(text: &str) -> Vec<OutputRect> {
    let mut out = Vec::new();
    for line in text.lines() {
        if !line.contains(" connected") {
            continue;
        }
        let primary = line.split_whitespace().any(|tok| tok == "primary");
        for tok in line.split_whitespace() {
            if let Some((x, y, width, height)) = parse_geometry_token(tok) {
                out.push(OutputRect {
                    primary,
                    x,
                    y,
                    width,
                    height,
                });
                break;
            }
        }
    }
    out
}

/// Parse primary output `(x, y, width, height)` from `xrandr --query`.
pub fn parse_xrandr_primary(text: &str) -> Option<(i32, i32, i32, i32)> {
    let outputs = parse_xrandr_outputs(text);
    outputs
        .iter()
        .find(|o| o.primary)
        .or_else(|| outputs.first())
        .map(|o| (o.x, o.y, o.width, o.height))
}

/// Pick the monitor containing `pointer` if provided, falling back to primary monitor.
pub fn probe_monitor_at(pointer: Option<(i32, i32)>) -> PrimaryMonitor {
    let xrandr_out = Command::new("xrandr")
        .arg("--query")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());

    let Some(outputs) = xrandr_out.as_deref().map(parse_xrandr_outputs) else {
        return PrimaryMonitor::default();
    };
    if outputs.is_empty() {
        return PrimaryMonitor::default();
    }
    let primary_rect = outputs
        .iter()
        .find(|o| o.primary)
        .or_else(|| outputs.first())
        .copied()
        .unwrap();
    let chosen = pointer
        .and_then(|(px, py)| {
            outputs
                .iter()
                .find(|o| px >= o.x && px < o.x + o.width && py >= o.y && py < o.y + o.height)
                .copied()
        })
        .unwrap_or(primary_rect);

    let mutter_state = if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        Command::new("gdbus")
            .args([
                "call",
                "--session",
                "--dest",
                "org.gnome.Mutter.DisplayConfig",
                "--object-path",
                "/org/gnome/Mutter/DisplayConfig",
                "--method",
                "org.gnome.Mutter.DisplayConfig.GetCurrentState",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
    } else {
        None
    };

    let scale = infer_x11_scale(
        (
            primary_rect.x,
            primary_rect.y,
            primary_rect.width,
            primary_rect.height,
        ),
        mutter_state.as_deref(),
    );
    PrimaryMonitor {
        x: chosen.x,
        y: chosen.y,
        width: chosen.width,
        height: chosen.height,
        scale,
    }
}

pub fn probe_primary_monitor() -> PrimaryMonitor {
    probe_monitor_at(None)
}

fn parse_geometry_token(tok: &str) -> Option<(i32, i32, i32, i32)> {
    let (wh, xy) = tok.split_once('+')?;
    let (w, h) = wh.split_once('x')?;
    let (x, y) = xy.split_once('+')?;
    Some((
        x.parse().ok()?,
        y.parse().ok()?,
        w.parse().ok()?,
        h.parse().ok()?,
    ))
}

/// Detect X11 -> logical point scale ratio using GNOME Mutter DisplayConfig when available,
/// matching XWayland's native scaling cleanly (e.g. 6880 X11 px on 3440 logical -> 2.0).
pub fn infer_x11_scale(xrandr_rect: (i32, i32, i32, i32), mutter_state: Option<&str>) -> f32 {
    if let Some(state) = mutter_state {
        for candidate_scale in [1.0_f32, 2.0, 3.0, 4.0] {
            let lx = (xrandr_rect.0 as f32 / candidate_scale).round() as i32;
            let ly = (xrandr_rect.1 as f32 / candidate_scale).round() as i32;
            let needle = format!("({lx}, {ly}, ");
            if state.contains(&needle) {
                return candidate_scale;
            }
        }
    }
    if xrandr_rect.2 >= 5000 || xrandr_rect.3 >= 2800 {
        2.0
    } else {
        1.0
    }
}

// ---------------------------------------------------------------------------
// Dynamic FFI bindings for X11 / XFixes / Cairo / PangoCairo
// ---------------------------------------------------------------------------

#[repr(C)]
struct XVisualInfo {
    visual: *mut c_void,
    visualid: c_ulong,
    screen: c_int,
    depth: c_int,
    class: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    colormap_size: c_int,
    bits_per_rgb: c_int,
}

#[repr(C)]
struct XSetWindowAttributes {
    background_pixmap: c_ulong,
    background_pixel: c_ulong,
    border_pixmap: c_ulong,
    border_pixel: c_ulong,
    bit_gravity: c_int,
    win_gravity: c_int,
    backing_store: c_int,
    backing_planes: c_ulong,
    backing_pixel: c_ulong,
    save_under: c_int,
    event_mask: c_long,
    do_not_propagate_mask: c_long,
    override_redirect: c_int,
    colormap: c_ulong,
    cursor: c_ulong,
}

#[repr(C)]
struct XWMHints {
    flags: c_long,
    input: c_int,
    initial_state: c_int,
    icon_pixmap: c_ulong,
    icon_window: c_ulong,
    icon_x: c_int,
    icon_y: c_int,
    icon_mask: c_ulong,
    window_group: c_ulong,
}

struct X11Api {
    _x11: Library,
    _xfixes: Option<Library>,
    open_display: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    close_display: unsafe extern "C" fn(*mut c_void) -> c_int,
    default_screen: unsafe extern "C" fn(*mut c_void) -> c_int,
    root_window: unsafe extern "C" fn(*mut c_void, c_int) -> c_ulong,
    match_visual_info:
        unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, *mut XVisualInfo) -> c_int,
    create_colormap: unsafe extern "C" fn(*mut c_void, c_ulong, *mut c_void, c_int) -> c_ulong,
    free_colormap: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int,
    create_window: unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_int,
        c_int,
        c_uint,
        c_uint,
        c_uint,
        c_int,
        c_uint,
        *mut c_void,
        c_ulong,
        *mut XSetWindowAttributes,
    ) -> c_ulong,
    destroy_window: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int,
    map_raised: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int,
    unmap_window: unsafe extern "C" fn(*mut c_void, c_ulong) -> c_int,
    move_resize_window:
        unsafe extern "C" fn(*mut c_void, c_ulong, c_int, c_int, c_uint, c_uint) -> c_int,
    create_gc: unsafe extern "C" fn(*mut c_void, c_ulong, c_ulong, *mut c_void) -> *mut c_void,
    free_gc: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    create_image: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        c_uint,
        c_int,
        c_int,
        *mut c_char,
        c_uint,
        c_uint,
        c_int,
        c_int,
    ) -> *mut c_void,
    put_image: unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        *mut c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_uint,
        c_uint,
    ) -> c_int,
    destroy_image: unsafe extern "C" fn(*mut c_void) -> c_int,
    flush: unsafe extern "C" fn(*mut c_void) -> c_int,
    intern_atom: unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_ulong,
    change_property: unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        c_ulong,
        c_ulong,
        c_int,
        c_int,
        *const u8,
        c_int,
    ) -> c_int,
    set_wm_hints: unsafe extern "C" fn(*mut c_void, c_ulong, *mut XWMHints) -> c_int,
    query_pointer: unsafe extern "C" fn(
        *mut c_void,
        c_ulong,
        *mut c_ulong,
        *mut c_ulong,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_int,
        *mut c_uint,
    ) -> c_int,
    xfixes_create_region:
        Option<unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_ulong>,
    xfixes_set_window_shape_region:
        Option<unsafe extern "C" fn(*mut c_void, c_ulong, c_int, c_int, c_int, c_ulong)>,
    xfixes_destroy_region: Option<unsafe extern "C" fn(*mut c_void, c_ulong)>,
}

impl X11Api {
    unsafe fn load() -> Option<Self> {
        let x11 = Library::new("libX11.so.6").ok()?;
        let xfixes = Library::new("libXfixes.so.3").ok();

        macro_rules! sym {
            ($lib:expr, $name:literal, $ty:ty) => {
                *$lib.get::<$ty>($name).ok()?
            };
        }

        let xfixes_create_region = xfixes
            .as_ref()
            .and_then(|l| l.get(b"XFixesCreateRegion\0").ok().map(|s| *s));
        let xfixes_set_window_shape_region = xfixes
            .as_ref()
            .and_then(|l| l.get(b"XFixesSetWindowShapeRegion\0").ok().map(|s| *s));
        let xfixes_destroy_region = xfixes
            .as_ref()
            .and_then(|l| l.get(b"XFixesDestroyRegion\0").ok().map(|s| *s));

        Some(Self {
            open_display: sym!(x11, b"XOpenDisplay\0", _),
            close_display: sym!(x11, b"XCloseDisplay\0", _),
            default_screen: sym!(x11, b"XDefaultScreen\0", _),
            root_window: sym!(x11, b"XRootWindow\0", _),
            match_visual_info: sym!(x11, b"XMatchVisualInfo\0", _),
            create_colormap: sym!(x11, b"XCreateColormap\0", _),
            free_colormap: sym!(x11, b"XFreeColormap\0", _),
            create_window: sym!(x11, b"XCreateWindow\0", _),
            destroy_window: sym!(x11, b"XDestroyWindow\0", _),
            map_raised: sym!(x11, b"XMapRaised\0", _),
            unmap_window: sym!(x11, b"XUnmapWindow\0", _),
            move_resize_window: sym!(x11, b"XMoveResizeWindow\0", _),
            create_gc: sym!(x11, b"XCreateGC\0", _),
            free_gc: sym!(x11, b"XFreeGC\0", _),
            create_image: sym!(x11, b"XCreateImage\0", _),
            put_image: sym!(x11, b"XPutImage\0", _),
            destroy_image: sym!(x11, b"XDestroyImage\0", _),
            flush: sym!(x11, b"XFlush\0", _),
            intern_atom: sym!(x11, b"XInternAtom\0", _),
            change_property: sym!(x11, b"XChangeProperty\0", _),
            set_wm_hints: sym!(x11, b"XSetWMHints\0", _),
            query_pointer: sym!(x11, b"XQueryPointer\0", _),
            _x11: x11,
            _xfixes: xfixes,
            xfixes_create_region,
            xfixes_set_window_shape_region,
            xfixes_destroy_region,
        })
    }
}

struct PangoCairoApi {
    _cairo: Library,
    _pango: Library,
    _pangocairo: Library,
    _gobject: Library,
    surface_create_for_data:
        unsafe extern "C" fn(*mut u8, c_int, c_int, c_int, c_int) -> *mut c_void,
    surface_destroy: unsafe extern "C" fn(*mut c_void),
    surface_flush: unsafe extern "C" fn(*mut c_void),
    cairo_create: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    cairo_destroy: unsafe extern "C" fn(*mut c_void),
    cairo_set_source_rgba: unsafe extern "C" fn(*mut c_void, f64, f64, f64, f64),
    cairo_set_line_width: unsafe extern "C" fn(*mut c_void, f64),
    cairo_move_to: unsafe extern "C" fn(*mut c_void, f64, f64),
    cairo_arc: unsafe extern "C" fn(*mut c_void, f64, f64, f64, f64, f64),
    cairo_close_path: unsafe extern "C" fn(*mut c_void),
    cairo_fill_preserve: unsafe extern "C" fn(*mut c_void),
    cairo_fill: unsafe extern "C" fn(*mut c_void),
    cairo_stroke: unsafe extern "C" fn(*mut c_void),
    cairo_save: unsafe extern "C" fn(*mut c_void),
    cairo_restore: unsafe extern "C" fn(*mut c_void),
    cairo_clip: unsafe extern "C" fn(*mut c_void),
    cairo_rectangle: unsafe extern "C" fn(*mut c_void, f64, f64, f64, f64),
    cairo_paint_with_alpha: Option<unsafe extern "C" fn(*mut c_void, f64)>,
    create_layout: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
    show_layout: unsafe extern "C" fn(*mut c_void, *mut c_void),
    font_desc_from_string: unsafe extern "C" fn(*const c_char) -> *mut c_void,
    font_desc_free: unsafe extern "C" fn(*mut c_void),
    layout_set_font_desc: unsafe extern "C" fn(*mut c_void, *mut c_void),
    layout_set_width: unsafe extern "C" fn(*mut c_void, c_int),
    layout_set_wrap: unsafe extern "C" fn(*mut c_void, c_int),
    layout_set_text: unsafe extern "C" fn(*mut c_void, *const c_char, c_int),
    layout_get_pixel_size: unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int),
    layout_get_line_count: unsafe extern "C" fn(*mut c_void) -> c_int,
    layout_get_line_readonly: unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void,
    layout_line_get_pixel_extents:
        Option<unsafe extern "C" fn(*mut c_void, *mut PangoRectangle, *mut PangoRectangle)>,
    object_unref: unsafe extern "C" fn(*mut c_void),
}

#[repr(C)]
#[derive(Default)]
struct PangoRectangle {
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
}

impl PangoCairoApi {
    unsafe fn load() -> Option<Self> {
        let cairo = Library::new("libcairo.so.2").ok()?;
        let pango = Library::new("libpango-1.0.so.0").ok()?;
        let pangocairo = Library::new("libpangocairo-1.0.so.0").ok()?;
        let gobject = Library::new("libgobject-2.0.so.0").ok()?;

        macro_rules! sym {
            ($lib:expr, $name:literal) => {
                *$lib.get($name).ok()?
            };
        }

        Some(Self {
            surface_create_for_data: sym!(cairo, b"cairo_image_surface_create_for_data\0"),
            surface_destroy: sym!(cairo, b"cairo_surface_destroy\0"),
            surface_flush: sym!(cairo, b"cairo_surface_flush\0"),
            cairo_create: sym!(cairo, b"cairo_create\0"),
            cairo_destroy: sym!(cairo, b"cairo_destroy\0"),
            cairo_set_source_rgba: sym!(cairo, b"cairo_set_source_rgba\0"),
            cairo_set_line_width: sym!(cairo, b"cairo_set_line_width\0"),
            cairo_move_to: sym!(cairo, b"cairo_move_to\0"),
            cairo_arc: sym!(cairo, b"cairo_arc\0"),
            cairo_close_path: sym!(cairo, b"cairo_close_path\0"),
            cairo_fill_preserve: sym!(cairo, b"cairo_fill_preserve\0"),
            cairo_fill: sym!(cairo, b"cairo_fill\0"),
            cairo_stroke: sym!(cairo, b"cairo_stroke\0"),
            cairo_save: sym!(cairo, b"cairo_save\0"),
            cairo_restore: sym!(cairo, b"cairo_restore\0"),
            cairo_clip: sym!(cairo, b"cairo_clip\0"),
            cairo_rectangle: sym!(cairo, b"cairo_rectangle\0"),
            cairo_paint_with_alpha: cairo.get(b"cairo_paint_with_alpha\0").ok().map(|s| *s),
            create_layout: sym!(pangocairo, b"pango_cairo_create_layout\0"),
            show_layout: sym!(pangocairo, b"pango_cairo_show_layout\0"),
            font_desc_from_string: sym!(pango, b"pango_font_description_from_string\0"),
            font_desc_free: sym!(pango, b"pango_font_description_free\0"),
            layout_set_font_desc: sym!(pango, b"pango_layout_set_font_description\0"),
            layout_set_width: sym!(pango, b"pango_layout_set_width\0"),
            layout_set_wrap: sym!(pango, b"pango_layout_set_wrap\0"),
            layout_set_text: sym!(pango, b"pango_layout_set_text\0"),
            layout_get_pixel_size: sym!(pango, b"pango_layout_get_pixel_size\0"),
            layout_get_line_count: sym!(pango, b"pango_layout_get_line_count\0"),
            layout_get_line_readonly: sym!(pango, b"pango_layout_get_line_readonly\0"),
            layout_line_get_pixel_extents: pango
                .get(b"pango_layout_line_get_pixel_extents\0")
                .ok()
                .map(|s| *s),
            object_unref: sym!(gobject, b"g_object_unref\0"),
            _cairo: cairo,
            _pango: pango,
            _pangocairo: pangocairo,
            _gobject: gobject,
        })
    }
}

struct OverlaySurface {
    win: c_ulong,
    gc: *mut c_void,
    mapped: bool,
    rect: (i32, i32, u32, u32),
}

impl OverlaySurface {
    unsafe fn new(
        x11: &X11Api,
        dpy: *mut c_void,
        root: c_ulong,
        visual: *mut c_void,
        cmap: c_ulong,
        rect: (i32, i32, u32, u32),
    ) -> Self {
        let mut attrs: XSetWindowAttributes = std::mem::zeroed();
        attrs.override_redirect = 1;
        attrs.colormap = cmap;
        attrs.background_pixel = 0;
        attrs.border_pixel = 0;
        let mask = (1 << 1) | (1 << 3) | (1 << 9) | (1 << 13);
        let win = (x11.create_window)(
            dpy,
            root,
            rect.0,
            rect.1,
            rect.2.max(1),
            rect.3.max(1),
            0,
            32,
            1, // InputOutput
            visual,
            mask,
            &mut attrs,
        );
        // Never take keyboard focus
        let mut hints: XWMHints = std::mem::zeroed();
        hints.flags = 1; // InputHint
        hints.input = 0;
        (x11.set_wm_hints)(dpy, win, &mut hints);

        // Set EWMH dock/above/sticky hints so compositors keep the capsule above normal windows.
        set_atom_list(
            x11,
            dpy,
            win,
            "_NET_WM_WINDOW_TYPE",
            &[
                "_NET_WM_WINDOW_TYPE_DOCK",
                "_NET_WM_WINDOW_TYPE_NOTIFICATION",
            ],
        );
        set_atom_list(
            x11,
            dpy,
            win,
            "_NET_WM_STATE",
            &[
                "_NET_WM_STATE_ABOVE",
                "_NET_WM_STATE_STICKY",
                "_NET_WM_STATE_SKIP_TASKBAR",
                "_NET_WM_STATE_SKIP_PAGER",
            ],
        );

        // Make entire window click-through (`ShapeInput = 2`).
        if let (Some(cr), Some(set_sh), Some(des)) = (
            x11.xfixes_create_region,
            x11.xfixes_set_window_shape_region,
            x11.xfixes_destroy_region,
        ) {
            let empty = cr(dpy, ptr::null(), 0);
            set_sh(dpy, win, 2, 0, 0, empty);
            des(dpy, empty);
        }

        let gc = (x11.create_gc)(dpy, win, 0, ptr::null_mut());
        Self {
            win,
            gc,
            mapped: false,
            rect,
        }
    }

    unsafe fn show(&mut self, x11: &X11Api, dpy: *mut c_void, rect: (i32, i32, u32, u32)) {
        if rect != self.rect {
            (x11.move_resize_window)(dpy, self.win, rect.0, rect.1, rect.2.max(1), rect.3.max(1));
            self.rect = rect;
        }
        if !self.mapped {
            (x11.map_raised)(dpy, self.win);
            self.mapped = true;
        }
    }

    unsafe fn hide(&mut self, x11: &X11Api, dpy: *mut c_void) {
        if self.mapped {
            (x11.unmap_window)(dpy, self.win);
            self.mapped = false;
        }
    }

    unsafe fn blit_argb(
        &self,
        x11: &X11Api,
        dpy: *mut c_void,
        visual: *mut c_void,
        w: u32,
        h: u32,
        pixels: &[u8],
    ) {
        let len = (w as usize) * (h as usize) * 4;
        if w == 0 || h == 0 || pixels.len() < len {
            return;
        }
        let malloc_buf = libc::malloc(len) as *mut c_char;
        if malloc_buf.is_null() {
            return;
        }
        ptr::copy_nonoverlapping(pixels.as_ptr(), malloc_buf as *mut u8, len);
        // ZPixmap = 2
        let img = (x11.create_image)(
            dpy,
            visual,
            32,
            2,
            0,
            malloc_buf,
            w,
            h,
            32,
            (w * 4) as c_int,
        );
        if img.is_null() {
            libc::free(malloc_buf as *mut c_void);
            return;
        }
        (x11.put_image)(dpy, self.win, self.gc, img, 0, 0, 0, 0, w, h);
        (x11.destroy_image)(img);
    }

    unsafe fn destroy(self, x11: &X11Api, dpy: *mut c_void) {
        if !self.gc.is_null() {
            (x11.free_gc)(dpy, self.gc);
        }
        (x11.destroy_window)(dpy, self.win);
    }
}

unsafe fn set_atom_list(x11: &X11Api, dpy: *mut c_void, win: c_ulong, prop: &str, atoms: &[&str]) {
    let Ok(c_prop) = CString::new(prop) else {
        return;
    };
    let Ok(c_atom_type) = CString::new("ATOM") else {
        return;
    };
    let prop_atom = (x11.intern_atom)(dpy, c_prop.as_ptr(), 0);
    let atom_type = (x11.intern_atom)(dpy, c_atom_type.as_ptr(), 0);
    let vals: Vec<c_ulong> = atoms
        .iter()
        .filter_map(|a| CString::new(*a).ok())
        .map(|s| (x11.intern_atom)(dpy, s.as_ptr(), 0))
        .collect();
    if !vals.is_empty() {
        (x11.change_property)(
            dpy,
            win,
            prop_atom,
            atom_type,
            32,
            0, // PropModeReplace
            vals.as_ptr() as *const u8,
            vals.len() as c_int,
        );
    }
}

// ---------------------------------------------------------------------------
// Pixel renderers (capsule, live card, snap ring)
// ---------------------------------------------------------------------------

fn write_premul_bgra(dst: &mut [u8], idx: usize, r: f32, g: f32, b: f32, a: f32) {
    let a = a.clamp(0.0, 1.0);
    dst[idx] = (b.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
    dst[idx + 1] = (g.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
    dst[idx + 2] = (r.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
    dst[idx + 3] = (a * 255.0 + 0.5) as u8;
}

/// Signed distance to an axis-aligned stadium capsule centered at `(cx, cy)` with size `(w, h)`.
fn sd_pill(px: f32, py: f32, cx: f32, cy: f32, w: f32, h: f32) -> f32 {
    let r = (h * 0.5).min(w * 0.5);
    let half_w = (w * 0.5 - r).max(0.0);
    let dx = (px - cx).abs() - half_w;
    let dy = (py - cy).abs();
    dx.max(0.0).hypot(dy) - r
}

#[allow(clippy::too_many_arguments)]
fn draw_capsule_argb(
    buf: &mut [u8],
    bw: u32,
    bh: u32,
    scale: f32,
    pill_w_logical: f32,
    pill_h_logical: f32,
    look: Look,
    glow_opacity: f32,
    meeting_recording: bool,
    dictating: bool,
    now_secs: f64,
) {
    buf.fill(0);
    let w = pill_w_logical * scale;
    let h = pill_h_logical * scale;
    let cx = bw as f32 * 0.5;
    // Pin pill bottom inside buffer above shadow_pad so expansions grow upward from bottom.
    let shadow_pad = CAPSULE_SHADOW_PAD_LOGICAL * scale;
    let cy = bh as f32 - shadow_pad - h * 0.5;
    let shadow_r = 4.0 * scale;
    let shadow_y = 1.0 * scale;
    let aa = 0.85 * scale.max(1.0);

    let dot_r = 2.8 * scale;
    let dot_cx = if dictating {
        cx - w * 0.5 + 4.0 * scale + dot_r
    } else {
        cx
    };
    let dot_cy = cy;
    let dot_alpha = if meeting_recording {
        (0.55 + 0.45 * (now_secs * std::f64::consts::TAU / 1.4).sin()) as f32
    } else {
        0.0
    };

    for py_i in 0..bh {
        let py = py_i as f32 + 0.5;
        for px_i in 0..bw {
            let px = px_i as f32 + 0.5;
            let d = sd_pill(px, py, cx, cy, w, h);

            // Soft outer glow under active states (`PillTint.glow`: 0.55, 0.16, 0.04).
            let mut out_pr = 0.0_f32;
            let mut out_pg = 0.0_f32;
            let mut out_pb = 0.0_f32;
            let mut out_a = 0.0_f32;

            if glow_opacity > 0.002 {
                let ds = sd_pill(px, py - shadow_y, cx, cy, w, h);
                if ds > -aa && ds < shadow_r {
                    let t = (1.0 - ds.max(0.0) / shadow_r).powf(2.0);
                    out_a = glow_opacity * 0.65 * t;
                    out_pr = GLOW_R * out_a;
                    out_pg = GLOW_G * out_a;
                    out_pb = GLOW_B * out_a;
                }
            }

            // Inside capsule pill: exact match to Swift LinearGradient
            // stops: (0, 0,0,0,1) -> (0.5, EMBER, strength) -> (1, 0,0,0,1).
            let fill_cov = (0.5 - d / aa).clamp(0.0, 1.0);
            if fill_cov > 0.0 {
                let u = ((px - (cx - w * 0.5)) / w).clamp(0.0, 1.0);
                let hw = look.half_width.max(0.01);
                let dist_center = ((u - 0.5).abs() / hw).min(1.0);
                let center_w = 1.0 - dist_center;
                let edge_w = 1.0 - center_w;

                // Interpolate in premultiplied color space just like CoreGraphics/SwiftUI gradients
                let mut pr = EMBER_R * center_w * look.strength;
                let mut pg = EMBER_G * center_w * look.strength;
                let mut pb = EMBER_B * center_w * look.strength;
                let mut pa = center_w * look.strength + edge_w;

                // Meeting recording red light
                if dot_alpha > 0.0 {
                    let dd = (px - dot_cx).hypot(py - dot_cy) - dot_r;
                    let dc = (0.5 - dd / aa).clamp(0.0, 1.0) * dot_alpha;
                    if dc > 0.0 {
                        let inv_d = 1.0 - dc;
                        pr = 0.96 * dc + pr * inv_d;
                        pg = 0.25 * dc + pg * inv_d;
                        pb = 0.20 * dc + pb * inv_d;
                        pa = dc + pa * inv_d;
                    }
                }

                // Scale by SDF coverage and composite premul over shadow
                pr *= fill_cov;
                pg *= fill_cov;
                pb *= fill_cov;
                pa *= fill_cov;

                let inv = 1.0 - pa;
                out_pr = pr + out_pr * inv;
                out_pg = pg + out_pg * inv;
                out_pb = pb + out_pb * inv;
                out_a = pa + out_a * inv;
            }

            if out_a > 0.002 {
                let idx = ((py_i * bw + px_i) * 4) as usize;
                buf[idx] = (out_pb.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                buf[idx + 1] = (out_pg.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                buf[idx + 2] = (out_pr.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                buf[idx + 3] = (out_a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
}

unsafe fn draw_rounded_rect_cairo(
    pc: &PangoCairoApi,
    cr: *mut c_void,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    r: f64,
) {
    let r = r.min(w * 0.5).min(h * 0.5).max(0.0);
    let deg = std::f64::consts::PI / 180.0;
    (pc.cairo_move_to)(cr, x + r, y);
    (pc.cairo_arc)(cr, x + w - r, y + r, r, -90.0 * deg, 0.0);
    (pc.cairo_arc)(cr, x + w - r, y + h - r, r, 0.0, 90.0 * deg);
    (pc.cairo_arc)(cr, x + r, y + h - r, r, 90.0 * deg, 180.0 * deg);
    (pc.cairo_arc)(cr, x + r, y + r, r, 180.0 * deg, 270.0 * deg);
    (pc.cairo_close_path)(cr);
}

/// Trim overly long text from the front to stay comfortably inside ~5 wrapped lines.
pub fn tail_words_for_card(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        return text.to_string();
    }
    let slice_start = text.len() - max_chars;
    let aligned = text[slice_start..]
        .char_indices()
        .find(|(_, c)| c.is_whitespace())
        .map(|(i, _)| slice_start + i + 1)
        .unwrap_or_else(|| {
            // Find valid UTF-8 boundary
            let mut idx = slice_start;
            while idx < text.len() && !text.is_char_boundary(idx) {
                idx += 1;
            }
            idx
        });
    format!("… {}", text[aligned..].trim_start())
}

#[allow(clippy::too_many_arguments)]
fn draw_live_card_argb(
    pc: &PangoCairoApi,
    text: &str,
    scale: f32,
    level: f32,
    listening: bool,
) -> Option<(u32, u32, Vec<u8>)> {
    let w = (LIVE_CARD_WIDTH_LOGICAL * scale).round() as i32;
    let pad_h = (LIVE_PAD_H_LOGICAL * scale) as f64;
    let pad_v = (LIVE_PAD_V_LOGICAL * scale) as f64;
    let radius = (LIVE_CORNER_LOGICAL * scale) as f64;
    let text_w = ((w as f64) - 2.0 * pad_h - 14.0 * (scale as f64)).max(40.0);
    let display_text = tail_words_for_card(text, 280);
    let c_text = CString::new(display_text).ok()?;
    let font_str = CString::new(format!("Sans {}px", (LIVE_FONT_SIZE_PT * scale).round())).ok()?;

    // Measure text height with a 1x1 scratch Cairo surface first
    let mut scratch = [0u8; 4];
    unsafe {
        let s_surf = (pc.surface_create_for_data)(scratch.as_mut_ptr(), 0, 1, 1, 4);
        if s_surf.is_null() {
            return None;
        }
        let s_cr = (pc.cairo_create)(s_surf);
        let layout = (pc.create_layout)(s_cr);
        let fdesc = (pc.font_desc_from_string)(font_str.as_ptr());
        (pc.layout_set_font_desc)(layout, fdesc);
        (pc.font_desc_free)(fdesc);
        (pc.layout_set_width)(layout, (text_w * 1024.0) as c_int);
        (pc.layout_set_wrap)(layout, 2); // PANGO_WRAP_WORD_CHAR
        (pc.layout_set_text)(layout, c_text.as_ptr(), -1);
        let mut lw = 0;
        let mut lh = 0;
        (pc.layout_get_pixel_size)(layout, &mut lw, &mut lh);
        let max_text_h =
            (LIVE_FONT_SIZE_PT * 1.45 * LIVE_CARD_MAX_LINES as f32 * scale).round() as i32;
        let clipped_lh = lh
            .min(max_text_h)
            .max((LIVE_FONT_SIZE_PT * 1.45 * scale).round() as i32);
        let h = (clipped_lh as f64 + 2.0 * pad_v).round() as i32;

        // Track last line right edge for the ember indicator dot
        let line_count = (pc.layout_get_line_count)(layout);
        let mut last_rect = PangoRectangle::default();
        if line_count > 0 {
            let line = (pc.layout_get_line_readonly)(layout, line_count - 1);
            if let Some(ext) = pc.layout_line_get_pixel_extents {
                if !line.is_null() {
                    let mut ink = PangoRectangle::default();
                    ext(line, &mut ink, &mut last_rect);
                }
            }
        }
        (pc.object_unref)(layout);
        (pc.cairo_destroy)(s_cr);
        (pc.surface_destroy)(s_surf);

        let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
        let surf = (pc.surface_create_for_data)(buf.as_mut_ptr(), 0, w, h, w * 4);
        if surf.is_null() {
            return None;
        }
        let cr = (pc.cairo_create)(surf);

        // Card fill (#12100e @ 0.94) + border (#4f2d1c @ 0.9)
        draw_rounded_rect_cairo(pc, cr, 1.0, 1.0, (w - 2) as f64, (h - 2) as f64, radius);
        (pc.cairo_set_source_rgba)(cr, 0.071, 0.063, 0.055, 0.94);
        (pc.cairo_fill_preserve)(cr);
        (pc.cairo_set_line_width)(cr, (scale.max(1.0)) as f64);
        (pc.cairo_set_source_rgba)(cr, 0.31, 0.176, 0.11, 0.85);
        (pc.cairo_stroke)(cr);

        // Clip inside text region; if text overflows 5 lines, offset upward so newest lines stay visible
        (pc.cairo_save)(cr);
        (pc.cairo_rectangle)(
            cr,
            pad_h,
            pad_v,
            text_w + 10.0 * scale as f64,
            clipped_lh as f64,
        );
        (pc.cairo_clip)(cr);

        let y_shift = (lh - clipped_lh).max(0) as f64;
        let layout = (pc.create_layout)(cr);
        let fdesc = (pc.font_desc_from_string)(font_str.as_ptr());
        (pc.layout_set_font_desc)(layout, fdesc);
        (pc.font_desc_free)(fdesc);
        (pc.layout_set_width)(layout, (text_w * 1024.0) as c_int);
        (pc.layout_set_wrap)(layout, 2);
        (pc.layout_set_text)(layout, c_text.as_ptr(), -1);
        (pc.cairo_move_to)(cr, pad_h, pad_v - y_shift);
        (pc.cairo_set_source_rgba)(cr, 0.933, 0.902, 0.863, 1.0);
        (pc.show_layout)(cr, layout);
        (pc.object_unref)(layout);

        // Live glowing ember dot after the last word while listening
        if listening {
            let dot_r = (LIVE_DOT_SIZE_LOGICAL * 0.5 * scale) as f64;
            let dot_x = (pad_h + last_rect.x as f64 + last_rect.width as f64 + 6.0 * scale as f64)
                .min((w as f64) - pad_h - dot_r);
            let dot_y = (pad_v - y_shift + last_rect.y as f64 + last_rect.height as f64 * 0.52)
                .clamp(pad_v + dot_r, (h as f64) - pad_v - dot_r);
            let alpha = 0.45 + 0.55 * level.clamp(0.0, 1.0) as f64;
            (pc.cairo_arc)(cr, dot_x, dot_y, dot_r, 0.0, std::f64::consts::TAU);
            (pc.cairo_set_source_rgba)(cr, 0.91, 0.41, 0.17, alpha);
            (pc.cairo_fill)(cr);
        }

        (pc.cairo_restore)(cr);
        (pc.surface_flush)(surf);
        (pc.cairo_destroy)(cr);
        (pc.surface_destroy)(surf);

        Some((w as u32, h as u32, buf))
    }
}

fn draw_snap_ring_argb(target: ScreenRect, bounds: ScreenRect, beads: &BeadFrame) -> Vec<u8> {
    let w = bounds.width.max(1) as u32;
    let h = bounds.height.max(1) as u32;
    let mut buf = vec![0u8; (w as usize) * (h as usize) * 4];
    let rx = (target.x - bounds.x) as f32 - snap::RING_OUTSET_PX as f32;
    let ry = (target.y - bounds.y) as f32 - snap::RING_OUTSET_PX as f32;
    let rw = (target.width + snap::RING_OUTSET_PX * 2) as f32;
    let rh = (target.height + snap::RING_OUTSET_PX * 2) as f32;
    let corner = snap::CORNER_RADIUS_PX;
    let cx = rx + rw * 0.5;
    let cy = ry + rh * 0.5;

    // 1. Subtle perimeter stroke around target bounds
    for py_i in 0..h {
        let py = py_i as f32 + 0.5;
        for px_i in 0..w {
            let px = px_i as f32 + 0.5;
            let dx = (px - cx).abs() - (rw * 0.5 - corner).max(0.0);
            let dy = (py - cy).abs() - (rh * 0.5 - corner).max(0.0);
            let d = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0) - corner;
            let dist = d.abs();
            if dist < 4.5 {
                let core = (1.3 - dist).clamp(0.0, 1.0);
                let halo = ((4.5 - dist) / 4.5).clamp(0.0, 1.0).powi(2);
                let a = (core * 0.62 + halo * 0.20).clamp(0.0, 1.0);
                if a > 0.01 {
                    let idx = ((py_i * w + px_i) * 4) as usize;
                    write_premul_bgra(&mut buf, idx, 0.91, 0.41, 0.17, a);
                }
            }
        }
    }

    // 2. Plot comet trail + beads + head
    let mut stamp = |pts: &[(f32, f32)], radius: f32, r: f32, g: f32, b: f32, alpha: f32| {
        for &(bx, by) in pts {
            let lx = bx - bounds.x as f32;
            let ly = by - bounds.y as f32;
            let min_x = (lx - radius - 2.0).floor().max(0.0) as u32;
            let max_x = (lx + radius + 2.0).ceil().min((w - 1) as f32) as u32;
            let min_y = (ly - radius - 2.0).floor().max(0.0) as u32;
            let max_y = (ly + radius + 2.0).ceil().min((h - 1) as f32) as u32;
            for py_i in min_y..=max_y {
                for px_i in min_x..=max_x {
                    let dist = ((px_i as f32 + 0.5) - lx).hypot((py_i as f32 + 0.5) - ly);
                    if dist < radius + 1.5 {
                        let cov = (1.0 - (dist / (radius + 1.5)).powi(2)) * alpha;
                        let idx = ((py_i * w + px_i) * 4) as usize;
                        // Additive-like bright blend over border
                        let cur_a = buf[idx + 3] as f32 / 255.0;
                        let new_a = (cur_a + cov * (1.0 - cur_a)).clamp(0.0, 1.0);
                        let cur_b = buf[idx] as f32 / 255.0;
                        let cur_g = buf[idx + 1] as f32 / 255.0;
                        let cur_r = buf[idx + 2] as f32 / 255.0;
                        buf[idx] = ((cur_b + b * cov * (1.0 - cur_b)) * 255.0).min(255.0) as u8;
                        buf[idx + 1] = ((cur_g + g * cov * (1.0 - cur_g)) * 255.0).min(255.0) as u8;
                        buf[idx + 2] = ((cur_r + r * cov * (1.0 - cur_r)) * 255.0).min(255.0) as u8;
                        buf[idx + 3] = (new_a * 255.0) as u8;
                    }
                }
            }
        }
    };

    stamp(&beads.trail, 2.2, 0.91, 0.41, 0.17, 0.35);
    stamp(&beads.beads, 3.0, 0.94, 0.54, 0.29, 0.85);
    stamp(&[beads.head], 4.2, 1.0, 0.84, 0.65, 1.0);
    buf
}

/// The capsule's show/hide fade: `PhononBar.swift` animates `.opacity(capsuleVisible ? 1 : 0)` with
/// `.easeOut(duration: 0.09)`, so the bar never pops in or out.
const CAPSULE_FADE_SECONDS: f32 = 0.09;

/// SwiftUI's `.easeOut`, the CSS `cubic-bezier(0, 0, 0.58, 1)`, at progress `x` in 0..=1.
fn ease_out(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    // control points (0,0) (0,0) (0.58,1) (1,1): solve bx(t) = x by bisection, return by(t)
    let bx = |t: f32| 3.0 * (1.0 - t) * t * t * 0.58 + t * t * t;
    let by = |t: f32| 3.0 * (1.0 - t) * t * t + t * t * t;
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if bx(mid) < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    by(0.5 * (lo + hi))
}

/// The capsule's opacity, eased from wherever it was toward 0 or 1.
struct Fade {
    from: f32,
    visible: bool,
    since: Instant,
}

impl Fade {
    fn hidden() -> Self {
        Self {
            from: 0.0,
            visible: false,
            since: Instant::now(),
        }
    }

    fn value(&self, now: Instant) -> f32 {
        let to = if self.visible { 1.0 } else { 0.0 };
        let t = now.duration_since(self.since).as_secs_f32() / CAPSULE_FADE_SECONDS;
        self.from + (to - self.from) * ease_out(t)
    }

    /// Head for `visible` from the current opacity, so a reversal mid-fade does not jump.
    fn retarget(&mut self, visible: bool, now: Instant) {
        if visible != self.visible {
            self.from = self.value(now);
            self.visible = visible;
            self.since = now;
        }
    }

    fn settled(&self, now: Instant) -> bool {
        now.duration_since(self.since).as_secs_f32() >= CAPSULE_FADE_SECONDS
    }
}

/// Scale a premultiplied BGRA buffer by `opacity` (every channel, as premultiplied alpha requires).
fn apply_opacity(buf: &mut [u8], opacity: f32) {
    if opacity >= 0.999 {
        return;
    }
    let k = (opacity.clamp(0.0, 1.0) * 256.0) as u32;
    for byte in buf.iter_mut() {
        *byte = ((*byte as u32 * k) >> 8) as u8;
    }
}

struct SizeSpring {
    w: f32,
    vw: f32,
    h: f32,
    vh: f32,
}

impl SizeSpring {
    fn new(w: f32, h: f32) -> Self {
        Self {
            w,
            vw: 0.0,
            h,
            vh: 0.0,
        }
    }

    /// SwiftUI `.spring(response: 0.11, dampingFraction: 0.90)` integrated cleanly.
    fn step(&mut self, tw: f32, th: f32, dt: f32) {
        let omega = std::f32::consts::TAU / 0.11;
        let damping = 0.90;
        let sub_dt = (dt * 0.5).min(0.012);
        for _ in 0..2 {
            let aw = omega * omega * (tw - self.w) - 2.0 * damping * omega * self.vw;
            let ah = omega * omega * (th - self.h) - 2.0 * damping * omega * self.vh;
            self.vw += aw * sub_dt;
            self.vh += ah * sub_dt;
            self.w += self.vw * sub_dt;
            self.h += self.vh * sub_dt;
        }
        if (self.w - tw).abs() < 0.05 && self.vw.abs() < 0.5 {
            self.w = tw;
            self.vw = 0.0;
        }
        if (self.h - th).abs() < 0.05 && self.vh.abs() < 0.5 {
            self.h = th;
            self.vh = 0.0;
        }
    }

    fn snap(&mut self, tw: f32, th: f32) {
        self.w = tw;
        self.h = th;
        self.vw = 0.0;
        self.vh = 0.0;
    }

    fn settled(&self, tw: f32, th: f32) -> bool {
        (self.w - tw).abs() <= 0.05 && (self.h - th).abs() <= 0.05
    }
}

unsafe fn query_pointer_pos(x11: &X11Api, dpy: *mut c_void, root: c_ulong) -> Option<(i32, i32)> {
    let mut root_ret = 0;
    let mut child_ret = 0;
    let mut rx = 0;
    let mut ry = 0;
    let mut wx = 0;
    let mut wy = 0;
    let mut mask = 0;
    if (x11.query_pointer)(
        dpy,
        root,
        &mut root_ret,
        &mut child_ret,
        &mut rx,
        &mut ry,
        &mut wx,
        &mut wy,
        &mut mask,
    ) != 0
    {
        Some((rx, ry))
    } else {
        None
    }
}

fn run_loop(hub: Arc<OverlayHub>) {
    let Some(x11) = (unsafe { X11Api::load() }) else {
        return;
    };
    let pango_cairo = unsafe { PangoCairoApi::load() };
    let dpy = unsafe { (x11.open_display)(ptr::null()) };
    if dpy.is_null() {
        return;
    }

    let screen = unsafe { (x11.default_screen)(dpy) };
    let root = unsafe { (x11.root_window)(dpy, screen) };
    let mut vinfo: XVisualInfo = unsafe { std::mem::zeroed() };
    // TrueColor = 4
    if unsafe { (x11.match_visual_info)(dpy, screen, 32, 4, &mut vinfo) } == 0
        || vinfo.visual.is_null()
    {
        unsafe { (x11.close_display)(dpy) };
        return;
    }
    let cmap = unsafe { (x11.create_colormap)(dpy, root, vinfo.visual, 0) };

    let initial_ptr = unsafe { query_pointer_pos(&x11, dpy, root) };
    let mut mon = probe_monitor_at(initial_ptr);
    let mut last_mon_probe = Instant::now();
    let cap_rect = capsule_window_rect(mon);
    let mut capsule_win =
        unsafe { OverlaySurface::new(&x11, dpy, root, vinfo.visual, cmap, cap_rect) };
    let mut live_win =
        unsafe { OverlaySurface::new(&x11, dpy, root, vinfo.visual, cmap, (0, 0, 120, 40)) };
    let mut snap_win =
        unsafe { OverlaySurface::new(&x11, dpy, root, vinfo.visual, cmap, (0, 0, 64, 64)) };

    let mut cap_buf = vec![0u8; (cap_rect.2 as usize) * (cap_rect.3 as usize) * 4];
    let mut spring = SizeSpring::new(40.0, 8.0);
    let mut fade = Fade::hidden();
    let mut smoother = indicator::Smoother::new();
    let mut was_listening = false;
    let mut last_tick = Instant::now();
    let mut last_static_sig: Option<(bool, bool, i32, i32, i32)> = None;
    let mut last_live_sig: Option<(String, bool, u8, i32)> = None;
    let started = Instant::now();

    loop {
        let now = Instant::now();
        let dt = now
            .duration_since(last_tick)
            .as_secs_f32()
            .clamp(0.001, 0.05);
        last_tick = now;

        let snapshot = {
            let mut s = hub.state.lock().unwrap();
            if let Some(until) = s.live_clear_at {
                if now >= until {
                    s.live_text.clear();
                    s.live_clear_at = None;
                }
            }
            if let Some(st @ Stage::Dropped { .. }) = s.stage {
                if indicator::finished(st, s.stage_since.elapsed().as_secs_f32()) {
                    s.stage = None;
                    s.stage_since = now;
                }
            }
            s.clone()
        };

        let listening_now = snapshot.stage == Some(Stage::Listening);
        let became_listening = listening_now && !was_listening;
        if became_listening {
            smoother = indicator::Smoother::new();
        }
        was_listening = listening_now;

        if became_listening || last_mon_probe.elapsed() >= Duration::from_secs(3) {
            let ptr_pos = unsafe { query_pointer_pos(&x11, dpy, root) };
            mon = probe_monitor_at(ptr_pos);
            last_mon_probe = now;
            let want_len = {
                let r = capsule_window_rect(mon);
                (r.2 as usize) * (r.3 as usize) * 4
            };
            if cap_buf.len() != want_len {
                cap_buf.resize(want_len, 0);
            }
            last_static_sig = None;
        }

        let smoothed_level = if listening_now {
            smoother.step(snapshot.level, dt)
        } else {
            0.0
        };
        let animating_capsule = snapshot.stage.is_some() || snapshot.meeting_recording;
        let show_capsule = snapshot.show_idle || animating_capsule;

        // Update Capsule
        let (tw, th) = target_shell_size(
            snapshot.stage,
            match snapshot.stage {
                None | Some(Stage::Dropped { .. }) => 0.0,
                Some(Stage::Listening) => smoothed_level.clamp(0.08, 1.0),
                Some(Stage::Processing) => 0.27,
            },
            snapshot.meeting_recording,
        );
        if show_capsule && !fade.visible && fade.value(now) <= 0.001 {
            // Appearing from nothing: start at the resting size, so the spring grows it while the
            // opacity fades in (the spring otherwise held the last dictation's size and the bar popped).
            let (rw, rh) = target_shell_size(None, 0.0, snapshot.meeting_recording);
            spring.snap(rw, rh);
        }
        fade.retarget(show_capsule, now);
        let opacity = if snapshot.reduced_motion {
            if show_capsule {
                1.0
            } else {
                0.0
            }
        } else {
            fade.value(now)
        };
        let fading = !fade.settled(now) && !snapshot.reduced_motion;
        if show_capsule || opacity > 0.001 {
            let energy = match snapshot.stage {
                None | Some(Stage::Dropped { .. }) => 0.0,
                Some(Stage::Listening) => smoothed_level.clamp(0.08, 1.0),
                Some(Stage::Processing) => 0.27,
            };
            if snapshot.reduced_motion {
                spring.snap(tw, th);
            } else {
                spring.step(tw, th, dt);
            }
            let elapsed = snapshot.stage_since.elapsed().as_secs_f32();
            let look = match snapshot.stage {
                None => Look {
                    half_width: 0.5,
                    heat: 0.0,
                    strength: if snapshot.meeting_recording {
                        0.35
                    } else {
                        0.0
                    },
                },
                Some(st) => indicator::look(st, elapsed, smoothed_level, snapshot.reduced_motion),
            };
            let glow_opacity = match snapshot.stage {
                None | Some(Stage::Dropped { .. }) => {
                    if snapshot.meeting_recording {
                        0.18
                    } else {
                        0.0
                    }
                }
                _ => 0.22 + energy * 0.12,
            };
            let rect = capsule_window_rect(mon);
            let static_sig = (
                snapshot.meeting_recording,
                snapshot.stage.is_none(),
                (spring.w * 20.0) as i32,
                rect.0,
                rect.1,
            );
            let need_redraw = animating_capsule
                || fading
                || last_static_sig != Some(static_sig)
                || !spring.settled(tw, th);
            if need_redraw {
                let dictating =
                    matches!(snapshot.stage, Some(Stage::Listening | Stage::Processing));
                draw_capsule_argb(
                    &mut cap_buf,
                    rect.2,
                    rect.3,
                    mon.scale,
                    spring.w,
                    spring.h,
                    look,
                    glow_opacity,
                    snapshot.meeting_recording,
                    dictating,
                    started.elapsed().as_secs_f64(),
                );
                apply_opacity(&mut cap_buf, opacity);
                unsafe {
                    capsule_win.show(&x11, dpy, rect);
                    capsule_win.blit_argb(&x11, dpy, vinfo.visual, rect.2, rect.3, &cap_buf);
                }
                last_static_sig = if snapshot.stage.is_none()
                    && !snapshot.meeting_recording
                    && !fading
                    && spring.settled(tw, th)
                {
                    Some(static_sig)
                } else {
                    None
                };
            }
        } else {
            last_static_sig = None;
            unsafe { capsule_win.hide(&x11, dpy) };
        }

        // Update Live Streaming Card
        let live_visible = snapshot.live_enabled && !snapshot.live_text.is_empty();
        if live_visible {
            if let Some(pc) = pango_cairo.as_ref() {
                let dot_bucket = (smoothed_level * 12.0) as u8;
                let sig = (
                    snapshot.live_text.clone(),
                    listening_now,
                    dot_bucket,
                    mon.width,
                );
                if last_live_sig.as_ref() != Some(&sig) {
                    if let Some((cw, ch, buf)) = draw_live_card_argb(
                        pc,
                        &snapshot.live_text,
                        mon.scale,
                        smoothed_level,
                        listening_now,
                    ) {
                        let lrect = live_card_window_rect(mon, ch as i32);
                        unsafe {
                            live_win.show(&x11, dpy, (lrect.0, lrect.1, cw, ch));
                            live_win.blit_argb(&x11, dpy, vinfo.visual, cw, ch, &buf);
                        }
                        last_live_sig = Some(sig);
                    }
                }
            }
        } else {
            last_live_sig = None;
            unsafe { live_win.hide(&x11, dpy) };
        }

        // Update TargetSnap Perimeter Ring
        if let Some(target) = snapshot.snap_rect {
            let bounds = target.overlay_bounds(None);
            let local_rect = RectF {
                x: (target.x - snap::RING_OUTSET_PX) as f32,
                y: (target.y - snap::RING_OUTSET_PX) as f32,
                width: (target.width + snap::RING_OUTSET_PX * 2) as f32,
                height: (target.height + snap::RING_OUTSET_PX * 2) as f32,
            };
            let phase = (snapshot.snap_started.elapsed().as_secs_f32() * 0.55).rem_euclid(1.0);
            let beads = snap::bead_frame(local_rect, snap::CORNER_RADIUS_PX, phase, 14, 7);
            let ring_buf = draw_snap_ring_argb(target, bounds, &beads);
            let srect = (
                bounds.x,
                bounds.y,
                bounds.width.max(1) as u32,
                bounds.height.max(1) as u32,
            );
            unsafe {
                snap_win.show(&x11, dpy, srect);
                snap_win.blit_argb(&x11, dpy, vinfo.visual, srect.2, srect.3, &ring_buf);
            }
        } else {
            unsafe { snap_win.hide(&x11, dpy) };
        }

        unsafe { (x11.flush)(dpy) };

        // Determine sleep duration: 60Hz while animating or settling spring, 5s parked at rest.
        let active_anim = animating_capsule
            || fading
            || snapshot.snap_rect.is_some()
            || snapshot.live_clear_at.is_some()
            || !spring.settled(tw, th);
        let wait_dur = if active_anim {
            Duration::from_millis(16)
        } else {
            Duration::from_secs(5)
        };
        let guard = hub.state.lock().unwrap();
        if guard.wake_seq == snapshot.wake_seq {
            let _ = hub.cvar.wait_timeout(guard, wait_dur);
        }
    }

    // Reachable only if loop breaks cleanly in future
    #[allow(unreachable_code)]
    unsafe {
        capsule_win.destroy(&x11, dpy);
        live_win.destroy(&x11, dpy);
        snap_win.destroy(&x11, dpy);
        (x11.free_colormap)(dpy, cmap);
        (x11.close_display)(dpy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ease_out_matches_swiftui_curve() {
        assert!(ease_out(0.0).abs() < 1e-4);
        assert!((ease_out(1.0) - 1.0).abs() < 1e-4);
        // cubic-bezier(0, 0, 0.58, 1) at x = 0.5 is about 0.69 (ease-out: ahead of linear)
        assert!((ease_out(0.5) - 0.69).abs() < 0.02, "{}", ease_out(0.5));
        let mut last = 0.0;
        for i in 1..=20 {
            let v = ease_out(i as f32 / 20.0);
            assert!(v >= last, "monotonic");
            last = v;
        }
    }

    #[test]
    fn the_capsule_fades_in_and_out_over_90_ms_without_jumping() {
        let t0 = Instant::now();
        let mut fade = Fade::hidden();
        assert_eq!(fade.value(t0), 0.0);
        fade.retarget(true, t0);
        let mid = t0 + Duration::from_millis(45);
        let v = fade.value(mid);
        assert!(v > 0.3 && v < 1.0, "{v}");
        assert!(!fade.settled(mid));
        let end = t0 + Duration::from_millis(90);
        assert!((fade.value(end) - 1.0).abs() < 1e-3);
        assert!(fade.settled(end));
        // reversing mid-fade starts from where it was, not from 1
        let mut back = Fade::hidden();
        back.retarget(true, t0);
        back.retarget(false, mid);
        assert!((back.value(mid) - v).abs() < 1e-3);
        assert!(back.value(mid + Duration::from_millis(90)) < 1e-3);
    }

    #[test]
    fn opacity_scales_every_premultiplied_channel() {
        let mut buf = vec![200u8, 100, 50, 255];
        apply_opacity(&mut buf, 0.5);
        assert_eq!(buf, vec![100, 50, 25, 127]);
        let mut full = vec![9u8, 9, 9, 9];
        apply_opacity(&mut full, 1.0);
        assert_eq!(full, vec![9, 9, 9, 9]);
    }

    #[test]
    fn parses_primary_xrandr_output() {
        let sample = "\
Screen 0: minimum 16 x 16, current 10336 x 6144, maximum 32767 x 32767
DP-2 connected primary 6880x2880+3456+2036 (normal left inverted right) 800mm x 330mm
   6880x2880 59.98*+
DP-3 connected 3456x6144+0+0 left (normal left) 700mm x 400mm
";
        assert_eq!(parse_xrandr_primary(sample), Some((3456, 2036, 6880, 2880)));
    }

    #[test]
    fn infers_xwayland_2x_scale_from_mutter_state() {
        let rect = (3456, 2036, 6880, 2880);
        let mutter = "..., [(1728, 1018, 1.0, uint32 0, true, [('DP-2', ...)]), (0, 0, 1.25, 1, false, ...)]";
        assert_eq!(infer_x11_scale(rect, Some(mutter)), 2.0);
        assert_eq!(infer_x11_scale((0, 0, 1920, 1080), None), 1.0);
    }

    #[test]
    fn capsule_and_live_card_center_bottom_of_primary() {
        let mon = PrimaryMonitor {
            x: 3456,
            y: 2036,
            width: 6880,
            height: 2880,
            scale: 2.0,
        };
        let (cx, cy, cw, ch) = capsule_window_rect(mon);
        assert_eq!(cw, 196);
        assert_eq!(ch, 60);
        assert_eq!(cx, 3456 + (6880 - 196) / 2);
        // Bottom of pill (h-shadow_pad) sits exact 14*2 = 28 px above monitor bottom
        assert_eq!(cy, 2036 + 2880 - 28 - 60 + 10);

        let (lx, ly, lw, lh) = live_card_window_rect(mon, 100);
        assert_eq!(lw, 1040);
        assert_eq!(lh, 100);
        assert_eq!(lx, 3456 + (6880 - 1040) / 2);
        assert_eq!(ly, cy - 20 - 100);
    }

    #[test]
    fn capsule_sdf_is_flat_in_middle_and_matches_mac_rest_gradient() {
        // Middle top edge of 80x16 pill centered at (98, 42) has radius 8, so y=34..50 stays flat (no diamond spike)
        let d_top_mid = sd_pill(98.0, 34.0, 98.0, 42.0, 80.0, 16.0);
        assert!(
            d_top_mid.abs() < 1e-4,
            "top mid edge should be zero: {d_top_mid}"
        );
        let d_above_mid = sd_pill(98.0, 26.0, 98.0, 42.0, 80.0, 16.0);
        assert!(
            (d_above_mid - 8.0).abs() < 1e-4,
            "must stay rectangular/stadium above middle: {d_above_mid}"
        );

        // Render resting capsule at 2x scale (80x16 px) inside 196x60 buffer
        let mut buf = vec![0u8; 196 * 60 * 4];
        let look = Look {
            half_width: 0.5,
            heat: 0.0,
            strength: 0.0,
        };
        draw_capsule_argb(
            &mut buf, 196, 60, 2.0, 40.0, 8.0, look, 0.0, false, false, 0.0,
        );
        let cy = (60.0 - 10.0 - 8.0) as usize; // 42
        let center_idx = (cy * 196 + 98) * 4;
        assert!(
            buf[center_idx + 3] <= 5,
            "resting capsule center should be nearly transparent: {}",
            buf[center_idx + 3]
        );
        let left_cap_idx = (cy * 196 + 60) * 4;
        assert!(
            buf[left_cap_idx + 3] > 230,
            "left end cap should be opaque black: {}",
            buf[left_cap_idx + 3]
        );
        assert_eq!(buf[left_cap_idx], 0);
        assert_eq!(buf[left_cap_idx + 1], 0);
        assert_eq!(buf[left_cap_idx + 2], 0);

        // Verify Listening ignite look renders warm ember center and dark end caps
        let ignite = indicator::look(Stage::Listening, 0.0, 0.0, false);
        draw_capsule_argb(
            &mut buf, 196, 60, 2.0, 72.0, 14.0, ignite, 0.30, false, true, 0.0,
        );
        let center_ember = (cy * 196 + 98) * 4;
        assert!(buf[center_ember + 3] > 210);
        assert!(buf[center_ember + 2] > buf[center_ember + 1]); // R > G > B (warm ember)
        assert!(buf[center_ember + 1] > buf[center_ember]);
    }

    #[test]
    fn tail_words_preserves_utf8_boundaries() {
        let text = "one two three four five six";
        assert_eq!(tail_words_for_card(text, 100), text);
        let tailed = tail_words_for_card("alpha beta gamma delta epsilon", 15);
        assert!(tailed.starts_with("… "));
    }
}
