//! Windows focus/textbox snap tracking, UI Automation focus restore, and native
//! layered click-through ember highlight overlay (`UpdateLayeredWindow`).

use std::ffi::c_void;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, SelectObject, AC_SRC_ALPHA,
    AC_SRC_OVER, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS,
};
use windows_sys::Win32::System::Threading::{
    AttachThreadInput, GetCurrentProcessId, GetCurrentThreadId, OpenProcess,
    QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent, HWINEVENTHOOK};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::SetFocus;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AllowSetForegroundWindow, BringWindowToTop, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, GetClassNameW, GetForegroundWindow, GetGUIThreadInfo, GetMessageW,
    GetWindowRect, GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow, KillTimer,
    PostMessageW, RegisterClassW, SetForegroundWindow, SetTimer, ShowWindow, TranslateMessage,
    UpdateLayeredWindow, ASFW_ANY, EVENT_OBJECT_FOCUS, EVENT_SYSTEM_FOREGROUND, GUITHREADINFO,
    HWND_TOPMOST, MSG, SET_WINDOW_POS_FLAGS, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
    SWP_SHOWWINDOW, SW_HIDE, SW_SHOWNOACTIVATE, ULW_ALPHA, WINEVENT_OUTOFCONTEXT, WM_APP,
    WM_DESTROY, WM_TIMER, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

use crate::snap::{
    bead_frame, is_browser_app, is_terminal_or_editor_app, ControlKind, FocusObservation, RectF,
    RememberedTarget, ScreenRect, SnapDecision, TargetSnapTracker, CORNER_RADIUS_PX,
    RING_OUTSET_PX,
};

// COM GUIDs & constants verified against UIAutomationClient.h
#[repr(C)]
#[derive(Clone, Copy)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const CLSID_CUI_AUTOMATION: Guid = Guid {
    data1: 0xff48_dba4,
    data2: 0x60ef,
    data3: 0x4201,
    data4: [0xaa, 0x87, 0x54, 0x10, 0x3e, 0xef, 0x59, 0x4e],
};
const IID_IUI_AUTOMATION: Guid = Guid {
    data1: 0x30cb_e57d,
    data2: 0xd9d0,
    data3: 0x452a,
    data4: [0xab, 0x13, 0x7a, 0xc5, 0xac, 0x48, 0x25, 0xee],
};
const IID_IUI_AUTOMATION_VALUE_PATTERN: Guid = Guid {
    data1: 0xa94c_d8b1,
    data2: 0x0844,
    data3: 0x4cd6,
    data4: [0x9d, 0x2d, 0x64, 0x05, 0x37, 0xab, 0x39, 0xe9],
};

const CLSCTX_INPROC_SERVER: u32 = 1;
const COINIT_MULTITHREADED: u32 = 0;
const UIA_COMBOBOX_CONTROL_TYPE_ID: i32 = 50003;
const UIA_EDIT_CONTROL_TYPE_ID: i32 = 50004;
const UIA_DOCUMENT_CONTROL_TYPE_ID: i32 = 50030;
const UIA_VALUE_PATTERN_ID: i32 = 10002;

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(reserved: *mut c_void, coinit: u32) -> i32;
    fn CoCreateInstance(
        rclsid: *const Guid,
        outer: *mut c_void,
        cls_context: u32,
        riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> i32;
    fn CoUninitialize();
}

struct ComPtr(*mut c_void);
unsafe impl Send for ComPtr {}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let vtbl = *(self.0 as *mut *mut *const c_void);
                let release: extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*vtbl.add(2));
                release(self.0);
            }
            self.0 = std::ptr::null_mut();
        }
    }
}

impl ComPtr {
    unsafe fn vtbl(&self) -> *const *const c_void {
        *(self.0 as *mut *const *const c_void)
    }
}

struct UiaClient {
    auto: ComPtr,
}

impl UiaClient {
    fn new() -> Option<Self> {
        unsafe {
            let hr_init = CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED);
            if hr_init < 0 && hr_init != -2147417850 {
                return None;
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let hr = CoCreateInstance(
                &CLSID_CUI_AUTOMATION,
                std::ptr::null_mut(),
                CLSCTX_INPROC_SERVER,
                &IID_IUI_AUTOMATION,
                &mut ptr,
            );
            if hr < 0 || ptr.is_null() {
                return None;
            }
            Some(Self { auto: ComPtr(ptr) })
        }
    }

    fn focused_element(&self) -> Option<UiaElement> {
        unsafe {
            let vtbl = self.auto.vtbl();
            let get_focused: extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(*vtbl.add(8));
            let mut elem: *mut c_void = std::ptr::null_mut();
            if get_focused(self.auto.0, &mut elem) >= 0 && !elem.is_null() {
                Some(UiaElement(ComPtr(elem)))
            } else {
                None
            }
        }
    }
}

struct UiaElement(ComPtr);

impl UiaElement {
    fn control_type(&self) -> Option<i32> {
        unsafe {
            let vtbl = self.0.vtbl();
            let f: extern "system" fn(*mut c_void, *mut i32) -> i32 =
                std::mem::transmute(*vtbl.add(21));
            let mut val = 0;
            (f(self.0 .0, &mut val) >= 0).then_some(val)
        }
    }

    fn is_password(&self) -> bool {
        unsafe {
            let vtbl = self.0.vtbl();
            let f: extern "system" fn(*mut c_void, *mut BOOL) -> i32 =
                std::mem::transmute(*vtbl.add(35));
            let mut val: BOOL = 0;
            f(self.0 .0, &mut val) >= 0 && val != 0
        }
    }

    fn bounding_rect(&self) -> Option<ScreenRect> {
        unsafe {
            let vtbl = self.0.vtbl();
            let f: extern "system" fn(*mut c_void, *mut RECT) -> i32 =
                std::mem::transmute(*vtbl.add(43));
            let mut r = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            if f(self.0 .0, &mut r) < 0 {
                return None;
            }
            let sr = ScreenRect {
                x: r.left,
                y: r.top,
                width: r.right.saturating_sub(r.left),
                height: r.bottom.saturating_sub(r.top),
            };
            sr.is_valid().then_some(sr)
        }
    }

    fn is_writable_value(&self) -> bool {
        unsafe {
            let vtbl = self.0.vtbl();
            let get_pat: extern "system" fn(
                *mut c_void,
                i32,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*vtbl.add(14));
            let mut pat_ptr: *mut c_void = std::ptr::null_mut();
            if get_pat(
                self.0 .0,
                UIA_VALUE_PATTERN_ID,
                &IID_IUI_AUTOMATION_VALUE_PATTERN,
                &mut pat_ptr,
            ) < 0
                || pat_ptr.is_null()
            {
                return false;
            }
            let pat = ComPtr(pat_ptr);
            let pv = pat.vtbl();
            let is_ro: extern "system" fn(*mut c_void, *mut BOOL) -> i32 =
                std::mem::transmute(*pv.add(5));
            let mut ro: BOOL = 1;
            is_ro(pat.0, &mut ro) >= 0 && ro == 0
        }
    }

    fn set_focus(&self) -> bool {
        unsafe {
            let vtbl = self.0.vtbl();
            let f: extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(*vtbl.add(3));
            f(self.0 .0) >= 0
        }
    }
}

#[derive(Debug, Clone)]
enum Msg {
    FocusEvent,
    RecordingChanged(bool),
    ResolveForDictationStart(Sender<Option<RememberedTarget>>),
    PrepareForPaste(Sender<Option<RememberedTarget>>),
    DidFinishPaste(bool),
    CancelPass,
    Stop,
}

static TX: OnceLock<Mutex<Sender<Msg>>> = OnceLock::new();

pub fn start() {
    if TX.get().is_some() {
        return;
    }
    let (tx, rx) = mpsc::channel();
    if TX.set(Mutex::new(tx)).is_err() {
        return;
    }
    std::thread::spawn(move || worker_loop(rx));
}

pub fn stop() {
    send_msg(Msg::Stop);
}

pub fn set_recording(recording: bool) {
    send_msg(Msg::RecordingChanged(recording));
}

pub fn resolve_for_dictation_start() -> Option<RememberedTarget> {
    let (tx, rx) = mpsc::channel();
    send_msg(Msg::ResolveForDictationStart(tx));
    rx.recv_timeout(Duration::from_millis(350)).ok().flatten()
}

pub fn prepare_for_paste() -> Option<RememberedTarget> {
    let (tx, rx) = mpsc::channel();
    send_msg(Msg::PrepareForPaste(tx));
    rx.recv_timeout(Duration::from_millis(450)).ok().flatten()
}

pub fn did_finish_paste(succeeded: bool) {
    send_msg(Msg::DidFinishPaste(succeeded));
}

pub fn cancel_pass() {
    send_msg(Msg::CancelPass);
}

fn send_msg(msg: Msg) {
    if let Some(lock) = TX.get() {
        if let Ok(tx) = lock.lock() {
            let _ = tx.send(msg);
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct StoredWinTarget {
    target: RememberedTarget,
    uia: Option<UiaElement>,
}

fn worker_loop(rx: Receiver<Msg>) {
    let uia = UiaClient::new();
    let overlay = WinOverlayHandle::spawn();
    let _hook = WinFocusHook::install();
    let mut tracker = TargetSnapTracker::new();
    let mut stored: Option<StoredWinTarget> = None;
    let mut recording = false;
    let mut active_snap: Option<RememberedTarget> = None;
    let mut preview_deadline: Option<Instant> = None;
    let mut pulse_deadline: Option<Instant> = None;

    loop {
        let wait = if recording || active_snap.is_some() || preview_deadline.is_some() {
            Duration::from_millis(100)
        } else {
            Duration::from_millis(250)
        };
        match rx.recv_timeout(wait) {
            Ok(Msg::Stop) => {
                overlay.hide();
                overlay.close();
                unsafe { CoUninitialize() };
                break;
            }
            Ok(Msg::FocusEvent) => {}
            Ok(Msg::RecordingChanged(rec)) => {
                recording = rec;
                if !rec {
                    pulse_deadline = None;
                }
            }
            Ok(Msg::ResolveForDictationStart(reply)) => {
                let snapped = step_probe(uia.as_ref(), &mut tracker, &mut stored);
                active_snap = snapped.clone();
                if let Some(ref t) = snapped {
                    preview_deadline = None;
                    overlay.show(t.rect, false);
                }
                let _ = reply.send(snapped);
            }
            Ok(Msg::PrepareForPaste(reply)) => {
                let Some(snapped) = active_snap.take() else {
                    let _ = reply.send(None);
                    continue;
                };
                if !is_hwnd_alive(snapped.window_id) {
                    overlay.hide();
                    let _ = reply.send(None);
                    continue;
                }
                let matching_uia = stored
                    .as_ref()
                    .filter(|s| s.target.window_id == snapped.window_id)
                    .and_then(|s| s.uia.as_ref());
                let restored = restore_win_focus(&snapped, matching_uia);
                let _ = reply.send(restored.then_some(snapped));
            }
            Ok(Msg::DidFinishPaste(ok)) => {
                active_snap = None;
                if ok {
                    if let Some(ref s) = stored {
                        overlay.show(s.target.rect, true);
                        pulse_deadline = Some(Instant::now() + Duration::from_millis(450));
                        continue;
                    }
                }
                overlay.hide();
            }
            Ok(Msg::CancelPass) => {
                active_snap = None;
                pulse_deadline = None;
                overlay.hide();
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        if let Some(deadline) = pulse_deadline {
            if Instant::now() >= deadline {
                pulse_deadline = None;
                overlay.hide();
            }
            continue;
        }
        if let Some(deadline) = preview_deadline {
            if !recording && active_snap.is_none() && Instant::now() >= deadline {
                preview_deadline = None;
                overlay.hide();
            }
        }

        if let Some(snapped) = step_probe(uia.as_ref(), &mut tracker, &mut stored) {
            if recording {
                active_snap = Some(snapped.clone());
                preview_deadline = None;
                overlay.show(snapped.rect, false);
            } else if active_snap.is_none() && preview_deadline.is_none() {
                preview_deadline = Some(Instant::now() + Duration::from_millis(3500));
                overlay.show(snapped.rect, false);
            }
        } else if !recording && active_snap.is_none() && preview_deadline.is_none() {
            overlay.hide();
        }
    }
}

fn step_probe(
    uia: Option<&UiaClient>,
    tracker: &mut TargetSnapTracker,
    stored: &mut Option<StoredWinTarget>,
) -> Option<RememberedTarget> {
    let (obs, uia_elem) = probe_foreground_win(uia)?;
    let alive = tracker
        .remembered()
        .is_some_and(|r| is_hwnd_alive(r.window_id));
    match tracker.evaluate(obs, alive) {
        SnapDecision::RememberCurrent(t) => {
            *stored = Some(StoredWinTarget {
                target: t,
                uia: uia_elem,
            });
            None
        }
        SnapDecision::SnapTo(t) => Some(t),
        SnapDecision::Clear => {
            *stored = None;
            None
        }
        SnapDecision::KeepArmed => None,
    }
}

fn is_hwnd_alive(hwnd: isize) -> bool {
    hwnd != 0 && unsafe { IsWindow(hwnd as HWND) != 0 && IsIconic(hwnd as HWND) == 0 }
}

fn restore_win_focus(target: &RememberedTarget, uia_elem: Option<&UiaElement>) -> bool {
    let hwnd = target.window_id as HWND;
    if hwnd.is_null() || unsafe { IsWindow(hwnd) } == 0 {
        return false;
    }
    unsafe {
        let _ = AllowSetForegroundWindow(ASFW_ANY);
        let cur_tid = GetCurrentThreadId();
        let fg = GetForegroundWindow();
        let fg_tid = if fg.is_null() {
            0
        } else {
            GetWindowThreadProcessId(fg, std::ptr::null_mut())
        };
        let target_tid = GetWindowThreadProcessId(hwnd, std::ptr::null_mut());
        if fg_tid != 0 && fg_tid != cur_tid {
            AttachThreadInput(cur_tid, fg_tid, 1);
        }
        if target_tid != 0 && target_tid != cur_tid {
            AttachThreadInput(cur_tid, target_tid, 1);
        }
        let _ = BringWindowToTop(hwnd);
        let _ = SetForegroundWindow(hwnd);
        if target.focus_id != 0 && IsWindow(target.focus_id as HWND) != 0 {
            SetFocus(target.focus_id as HWND);
        }
        if target_tid != 0 && target_tid != cur_tid {
            AttachThreadInput(cur_tid, target_tid, 0);
        }
        if fg_tid != 0 && fg_tid != cur_tid {
            AttachThreadInput(cur_tid, fg_tid, 0);
        }
    }
    if let Some(el) = uia_elem {
        let _ = el.set_focus();
    }
    std::thread::sleep(Duration::from_millis(60));
    unsafe { GetForegroundWindow() == hwnd }
}

fn probe_foreground_win(uia: Option<&UiaClient>) -> Option<(FocusObservation, Option<UiaElement>)> {
    let hwnd = unsafe { GetForegroundWindow() };
    if hwnd.is_null() {
        return None;
    }
    let mut pid: u32 = 0;
    let tid = unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    let own = pid == unsafe { GetCurrentProcessId() };
    let app = process_stem(pid).unwrap_or_default();
    let title = window_title(hwnd);
    let browser = is_browser_app(&app);

    if own {
        return Some((
            FocusObservation {
                pid,
                app,
                window_id: hwnd as isize,
                focus_id: hwnd as isize,
                window_title: title,
                is_browser: browser,
                is_own_process: true,
                kind: ControlKind::OtherNonEditable,
                rect: None,
                observed_at_ms: now_ms(),
                token: None,
            },
            None,
        ));
    }

    let mut gui = GUITHREADINFO {
        cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    let has_gui = tid != 0 && unsafe { GetGUIThreadInfo(tid, &mut gui) != 0 };
    let focus_hwnd = if has_gui && !gui.hwndFocus.is_null() {
        gui.hwndFocus
    } else {
        hwnd
    };
    let focus_class = window_class(focus_hwnd);

    // 1. Query UI Automation for precise in-control bounds & password/editable state.
    if let Some(elem) = uia.and_then(UiaClient::focused_element) {
        if elem.is_password() {
            return Some((
                FocusObservation {
                    pid,
                    app,
                    window_id: hwnd as isize,
                    focus_id: focus_hwnd as isize,
                    window_title: title,
                    is_browser: browser,
                    is_own_process: false,
                    kind: ControlKind::Secure,
                    rect: None,
                    observed_at_ms: now_ms(),
                    token: None,
                },
                None,
            ));
        }
        let ctype = elem.control_type().unwrap_or(0);
        let writable_doc = ctype == UIA_DOCUMENT_CONTROL_TYPE_ID && elem.is_writable_value();
        let is_edit = matches!(
            ctype,
            UIA_EDIT_CONTROL_TYPE_ID | UIA_COMBOBOX_CONTROL_TYPE_ID
        ) || writable_doc
            || (ctype == UIA_DOCUMENT_CONTROL_TYPE_ID && !browser);
        if is_edit {
            if let Some(r) = elem.bounding_rect().or_else(|| hwnd_rect(focus_hwnd)) {
                return Some((
                    FocusObservation {
                        pid,
                        app,
                        window_id: hwnd as isize,
                        focus_id: focus_hwnd as isize,
                        window_title: title,
                        is_browser: browser,
                        is_own_process: false,
                        kind: ControlKind::TextInput,
                        rect: Some(r),
                        observed_at_ms: now_ms(),
                        token: None,
                    },
                    Some(elem),
                ));
            }
        }
    }

    // 2. Native Win32 Edit / RichEdit / Terminal / IDE window fallback.
    let kind = if is_native_edit_class(&focus_class) {
        ControlKind::TextInput
    } else if is_terminal_or_editor_app(&app) {
        ControlKind::TerminalOrEditor
    } else if browser {
        ControlKind::NonEditableBrowser
    } else {
        ControlKind::OtherNonEditable
    };
    let rect = hwnd_rect(focus_hwnd).or_else(|| hwnd_rect(hwnd));
    Some((
        FocusObservation {
            pid,
            app,
            window_id: hwnd as isize,
            focus_id: focus_hwnd as isize,
            window_title: title,
            is_browser: browser,
            is_own_process: false,
            kind,
            rect,
            observed_at_ms: now_ms(),
            token: None,
        },
        None,
    ))
}

pub fn is_native_edit_class(class: &str) -> bool {
    let lower = class.to_ascii_lowercase();
    lower == "edit"
        || lower.starts_with("richedit")
        || lower.contains("scintilla")
        || lower.contains("textbox")
}

fn hwnd_rect(hwnd: HWND) -> Option<ScreenRect> {
    if hwnd.is_null() {
        return None;
    }
    let mut r = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    if unsafe { GetWindowRect(hwnd, &mut r) } == 0 {
        return None;
    }
    let sr = ScreenRect {
        x: r.left,
        y: r.top,
        width: r.right.saturating_sub(r.left),
        height: r.bottom.saturating_sub(r.top),
    };
    sr.is_valid().then_some(sr)
}

fn window_class(hwnd: HWND) -> String {
    let mut buf = [0u16; 256];
    let len = unsafe { GetClassNameW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
    String::from_utf16_lossy(&buf[..len.max(0) as usize])
}

fn window_title(hwnd: HWND) -> String {
    let mut buf = [0u16; 512];
    let len = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32) };
    String::from_utf16_lossy(&buf[..len.max(0) as usize])
}

fn process_stem(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    unsafe {
        let proc_h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if proc_h.is_null() {
            return None;
        }
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(proc_h, 0, buf.as_mut_ptr(), &mut len);
        windows_sys::Win32::Foundation::CloseHandle(proc_h);
        if ok == 0 || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        std::path::Path::new(&full)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
    }
}

struct WinFocusHook;

impl WinFocusHook {
    fn install() -> Self {
        std::thread::spawn(|| unsafe {
            let h1: HWINEVENTHOOK = SetWinEventHook(
                EVENT_SYSTEM_FOREGROUND,
                EVENT_SYSTEM_FOREGROUND,
                std::ptr::null_mut(),
                Some(win_event_cb),
                0,
                0,
                WINEVENT_OUTOFCONTEXT,
            );
            let h2: HWINEVENTHOOK = SetWinEventHook(
                EVENT_OBJECT_FOCUS,
                EVENT_OBJECT_FOCUS,
                std::ptr::null_mut(),
                Some(win_event_cb),
                0,
                0,
                WINEVENT_OUTOFCONTEXT,
            );
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if !h1.is_null() {
                UnhookWinEvent(h1);
            }
            if !h2.is_null() {
                UnhookWinEvent(h2);
            }
        });
        Self
    }
}

unsafe extern "system" fn win_event_cb(
    _hook: HWINEVENTHOOK,
    _event: u32,
    _hwnd: HWND,
    _id_object: i32,
    _id_child: i32,
    _thread: u32,
    _time: u32,
) {
    send_msg(Msg::FocusEvent);
}

// MARK: Layered click-through orbiting ember ring overlay (Win32)

const WM_SNAP_SHOW: u32 = WM_APP + 1;
const WM_SNAP_HIDE: u32 = WM_APP + 2;
const WM_SNAP_CLOSE: u32 = WM_APP + 3;
const TIMER_FRAME: usize = 1;

struct WinOverlayState {
    bounds: ScreenRect,
    target: ScreenRect,
    pulse: bool,
    visible: bool,
    started: Instant,
}

static OVERLAY_SHARED: OnceLock<Mutex<WinOverlayState>> = OnceLock::new();

struct WinOverlayHandle {
    hwnd: isize,
}

impl WinOverlayHandle {
    fn spawn() -> Self {
        let _ = OVERLAY_SHARED.set(Mutex::new(WinOverlayState {
            bounds: ScreenRect {
                x: 0,
                y: 0,
                width: 100,
                height: 60,
            },
            target: ScreenRect {
                x: 0,
                y: 0,
                width: 60,
                height: 24,
            },
            pulse: false,
            visible: false,
            started: Instant::now(),
        }));
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || unsafe {
            let class_name: Vec<u16> = "PhononSnapRingClass\0".encode_utf16().collect();
            let hinst =
                windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null());
            let wc = WNDCLASSW {
                lpfnWndProc: Some(overlay_wndproc),
                hInstance: hinst,
                lpszClassName: class_name.as_ptr(),
                ..std::mem::zeroed()
            };
            RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_NOACTIVATE
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW,
                class_name.as_ptr(),
                std::ptr::null(),
                WS_POPUP,
                0,
                0,
                100,
                60,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            let _ = tx.send(hwnd as isize);
            if hwnd.is_null() {
                return;
            }
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        });
        let hwnd = rx.recv_timeout(Duration::from_millis(500)).unwrap_or(0);
        Self { hwnd }
    }

    fn show(&self, rect: ScreenRect, pulse: bool) {
        if self.hwnd == 0 {
            return;
        }
        if let Some(lock) = OVERLAY_SHARED.get() {
            if let Ok(mut s) = lock.lock() {
                s.bounds = rect.overlay_bounds(None);
                s.target = rect;
                s.pulse = pulse;
                s.visible = true;
            }
        }
        unsafe { PostMessageW(self.hwnd as HWND, WM_SNAP_SHOW, 0, 0) };
    }

    fn hide(&self) {
        if self.hwnd == 0 {
            return;
        }
        if let Some(lock) = OVERLAY_SHARED.get() {
            if let Ok(mut s) = lock.lock() {
                s.visible = false;
            }
        }
        unsafe { PostMessageW(self.hwnd as HWND, WM_SNAP_HIDE, 0, 0) };
    }

    fn close(&self) {
        if self.hwnd != 0 {
            unsafe { PostMessageW(self.hwnd as HWND, WM_SNAP_CLOSE, 0, 0) };
        }
    }
}

unsafe extern "system" fn overlay_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_SNAP_SHOW => {
            render_layered_ring(hwnd);
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            SetTimer(hwnd, TIMER_FRAME, 16, None);
            0
        }
        WM_SNAP_HIDE => {
            KillTimer(hwnd, TIMER_FRAME);
            ShowWindow(hwnd, SW_HIDE);
            0
        }
        WM_SNAP_CLOSE => {
            KillTimer(hwnd, TIMER_FRAME);
            DestroyWindow(hwnd);
            0
        }
        WM_TIMER => {
            render_layered_ring(hwnd);
            0
        }
        WM_DESTROY => {
            windows_sys::Win32::UI::WindowsAndMessaging::PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

unsafe fn render_layered_ring(hwnd: HWND) {
    let Some(lock) = OVERLAY_SHARED.get() else {
        return;
    };
    let Ok(s) = lock.lock() else {
        return;
    };
    if !s.visible {
        return;
    }
    let w = s.bounds.width.max(32);
    let h = s.bounds.height.max(24);
    let mut pixels = vec![0u32; (w as usize) * (h as usize)];
    let pad_x = (s.target.x - s.bounds.x - RING_OUTSET_PX) as f32;
    let pad_y = (s.target.y - s.bounds.y - RING_OUTSET_PX) as f32;
    let box_w = (s.target.width + RING_OUTSET_PX * 2) as f32;
    let box_h = (s.target.height + RING_OUTSET_PX * 2) as f32;
    let radius = CORNER_RADIUS_PX.min(box_w.min(box_h) / 3.0);
    let phase = (s.started.elapsed().as_secs_f32() / 2.2).rem_euclid(1.0);
    paint_argb_ring(
        &mut pixels,
        w,
        h,
        RectF {
            x: pad_x,
            y: pad_y,
            width: box_w,
            height: box_h,
        },
        radius,
        phase,
        s.pulse,
    );

    let screen_dc = windows_sys::Win32::Graphics::Gdi::GetDC(std::ptr::null_mut());
    let mem_dc = CreateCompatibleDC(screen_dc);
    let mut bi: BITMAPINFO = std::mem::zeroed();
    bi.bmiHeader = BITMAPINFOHEADER {
        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: w,
        biHeight: -h, // top-down DIB
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        ..std::mem::zeroed()
    };
    let mut bits: *mut c_void = std::ptr::null_mut();
    let bmp = CreateDIBSection(
        screen_dc,
        &bi,
        DIB_RGB_COLORS,
        &mut bits,
        std::ptr::null_mut(),
        0,
    );
    if !bmp.is_null() && !bits.is_null() {
        std::ptr::copy_nonoverlapping(pixels.as_ptr(), bits as *mut u32, pixels.len());
        let old = SelectObject(mem_dc, bmp);
        let pt_dst = POINT {
            x: s.bounds.x,
            y: s.bounds.y,
        };
        let sz = SIZE { cx: w, cy: h };
        let pt_src = POINT { x: 0, y: 0 };
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        let _ = UpdateLayeredWindow(
            hwnd, screen_dc, &pt_dst, &sz, mem_dc, &pt_src, 0, &blend, ULW_ALPHA,
        );
        let flags: SET_WINDOW_POS_FLAGS = SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW;
        let _ = windows_sys::Win32::UI::WindowsAndMessaging::SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            flags,
        );
        SelectObject(mem_dc, old);
        DeleteObject(bmp);
    }
    DeleteDC(mem_dc);
    windows_sys::Win32::Graphics::Gdi::ReleaseDC(std::ptr::null_mut(), screen_dc);
}

pub fn paint_argb_ring(
    pixels: &mut [u32],
    width: i32,
    height: i32,
    box_rect: RectF,
    radius: f32,
    phase: f32,
    pulse: bool,
) {
    let mut canvas = ArgbCanvas {
        pixels,
        width,
        height,
    };
    let steps = 160usize;
    let perimeter_alpha = if pulse { 0.92 } else { 0.45 };
    for s in 0..steps {
        let u = s as f32 / steps as f32;
        let (px, py) = crate::snap::rounded_rect_point(box_rect, radius, u);
        canvas.splat_dot(px, py, 2.5, (232, 105, 44), perimeter_alpha * 0.45);
        canvas.splat_dot(px, py, 1.0, (250, 158, 86), perimeter_alpha);
    }
    let bf = bead_frame(box_rect, radius, phase, 22, 4);
    for (i, &(px, py)) in bf.trail.iter().enumerate() {
        let decay = (1.0 - i as f32 / bf.trail.len().max(1) as f32).max(0.0);
        canvas.splat_dot(
            px,
            py,
            1.1 + 1.4 * decay,
            (250, 158, 86),
            0.85 * decay * decay,
        );
    }
    for (i, &(px, py)) in bf.beads.iter().enumerate() {
        let decay = (1.0 - i as f32 * 0.22).max(0.1);
        let r = if i == 0 { 3.3 } else { 2.6 - i as f32 * 0.35 };
        canvas.splat_dot(px, py, r * 1.9, (232, 105, 44), 0.35 * decay);
        let rgb = if i == 0 {
            (255, 224, 184)
        } else {
            (250, 158, 86)
        };
        canvas.splat_dot(px, py, r, rgb, decay);
    }
}

struct ArgbCanvas<'a> {
    pixels: &'a mut [u32],
    width: i32,
    height: i32,
}

impl ArgbCanvas<'_> {
    fn splat_dot(&mut self, cx: f32, cy: f32, radius: f32, rgb: (u8, u8, u8), alpha: f32) {
        let x0 = (cx - radius - 1.0).floor().max(0.0) as i32;
        let x1 = (cx + radius + 1.0).ceil().min((self.width - 1) as f32) as i32;
        let y0 = (cy - radius - 1.0).floor().max(0.0) as i32;
        let y1 = (cy + radius + 1.0).ceil().min((self.height - 1) as f32) as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > radius {
                    continue;
                }
                let cov = (1.0 - dist / radius.max(0.1)).clamp(0.0, 1.0);
                let a = (alpha * cov).clamp(0.0, 1.0);
                let idx = (y as usize) * (self.width as usize) + (x as usize);
                let dst = self.pixels[idx];
                let da = ((dst >> 24) & 0xff) as f32 / 255.0;
                let dr = ((dst >> 16) & 0xff) as f32 / 255.0;
                let dg = ((dst >> 8) & 0xff) as f32 / 255.0;
                let db = (dst & 0xff) as f32 / 255.0;
                let sr = (rgb.0 as f32 / 255.0) * a;
                let sg = (rgb.1 as f32 / 255.0) * a;
                let sb = (rgb.2 as f32 / 255.0) * a;
                let out_a = (a + da * (1.0 - a)).clamp(0.0, 1.0);
                let out_r = (sr + dr * (1.0 - a)).clamp(0.0, 1.0);
                let out_g = (sg + dg * (1.0 - a)).clamp(0.0, 1.0);
                let out_b = (sb + db * (1.0 - a)).clamp(0.0, 1.0);
                self.pixels[idx] = ((out_a * 255.0) as u32) << 24
                    | ((out_r * 255.0) as u32) << 16
                    | ((out_g * 255.0) as u32) << 8
                    | ((out_b * 255.0) as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paints_non_empty_premultiplied_argb_ring() {
        let mut pixels = vec![0u32; 240 * 100];
        paint_argb_ring(
            &mut pixels,
            240,
            100,
            RectF {
                x: 14.0,
                y: 14.0,
                width: 212.0,
                height: 72.0,
            },
            10.0,
            0.25,
            true,
        );
        let lit = pixels.iter().filter(|&&px| (px >> 24) > 0).count();
        assert!(lit > 100, "expected lit ring pixels, got {lit}");
        assert!(is_native_edit_class("RichEdit50W"));
        assert!(is_native_edit_class("Edit"));
        assert!(!is_native_edit_class("Chrome_RenderWidgetHostHWND"));
    }
}
