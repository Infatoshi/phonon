import AppKit
import ApplicationServices
import Combine
import QuartzCore
import SwiftUI

/// Classification of the currently focused desktop control for target snapping.
enum SnapControlKind: Equatable {
    case textInput
    case terminalOrEditor
    case nonEditableBrowser
    case otherNonEditable
    case secure
}

/// Snapshot of a valid editable target that Phonon can snap back to if focus
/// moves onto a non-editable browser view.
struct RememberedTarget: Equatable {
    let id: String
    let pid: pid_t
    let bundleID: String?
    let appName: String?
    let windowID: UInt32?
    let windowTitle: String?
    let urlHost: String?
    let kind: SnapControlKind
    /// Bounding rectangle in Quartz global top-left screen coordinates.
    let rectAX: CGRect
    let selectedRange: NSRange?
    let capturedAt: TimeInterval

    var isUsableAsSnapSource: Bool {
        kind == .textInput || kind == .terminalOrEditor
    }
}

/// Live probe of whatever is currently focused at an instant in time.
struct FocusObservation: Equatable {
    let pid: pid_t
    let bundleID: String?
    let appName: String?
    let windowID: UInt32?
    let windowTitle: String?
    let urlHost: String?
    let isBrowser: Bool
    let isDenied: Bool
    let isOwnProcess: Bool
    let controlKind: SnapControlKind
    let rectAX: CGRect?
    let observedAt: TimeInterval
}

enum TargetSnapDecision: Equatable {
    case rememberCurrent(RememberedTarget)
    case snapTo(RememberedTarget)
    case keepArmedNoOverlay
    case clear
}

/// Pure, cross-platform decision policy for browser click-off textbox snapping.
enum TargetSnapPolicy {
    static let maxAgeSeconds: TimeInterval = 300
    static let terminalAndEditorBundlePrefixes: [String] = [
        "com.apple.terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "com.github.wez.wezterm",
        "co.zeit.hyper",
        "com.cmuxterm.app",
        "dev.lapis.",
        "com.microsoft.vscode",
        "com.todesktop.230313mzl4w4u92",  // Cursor
        "com.exafunction.windsurf",
        "dev.zed.",
        "com.apple.dt.xcode",
        "com.jetbrains.",
    ]

    static func isTerminalOrEditor(_ bundleID: String?) -> Bool {
        guard let lower = bundleID?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !lower.isEmpty
        else { return false }
        return terminalAndEditorBundlePrefixes.contains { lower.hasPrefix($0) }
    }

    static func isValidTargetRect(_ rect: CGRect?) -> Bool {
        guard let rect, rect.width >= 16, rect.height >= 12 else { return false }
        return rect.origin.x.isFinite && rect.origin.y.isFinite
            && rect.width.isFinite && rect.height.isFinite
    }

    static func evaluate(
        current: FocusObservation,
        remembered: RememberedTarget?,
        rememberedStillAlive: Bool,
        sameBrowserTabStillActive: Bool = true,
        targetIdIfRemembered: String = UUID().uuidString
    ) -> TargetSnapDecision {
        if current.isOwnProcess {
            return .keepArmedNoOverlay
        }
        if current.controlKind == .secure || current.isDenied {
            // Never learn from or bridge across private/password inputs; if the user
            // landed inside a denied browser tab, also avoid snapping past privacy rules
            // unless we keep it armed silently.
            return current.controlKind == .secure ? .clear : .keepArmedNoOverlay
        }

        if (current.controlKind == .textInput || current.controlKind == .terminalOrEditor),
            let rect = current.rectAX,
            isValidTargetRect(rect)
        {
            let target = RememberedTarget(
                id: targetIdIfRemembered,
                pid: current.pid,
                bundleID: current.bundleID,
                appName: current.appName,
                windowID: current.windowID,
                windowTitle: current.windowTitle,
                urlHost: current.urlHost,
                kind: current.controlKind,
                rectAX: rect,
                selectedRange: nil,
                capturedAt: current.observedAt
            )
            return .rememberCurrent(target)
        }

        guard current.isBrowser,
            current.controlKind == .nonEditableBrowser,
            let prev = remembered,
            prev.isUsableAsSnapSource,
            rememberedStillAlive,
            current.observedAt - prev.capturedAt <= maxAgeSeconds
        else {
            return .keepArmedNoOverlay
        }

        // Same browser window: only snap if we are still on the same tab/page so switching
        // to another tab never targets a detached DOM node in the background tab.
        if let prevWin = prev.windowID, let curWin = current.windowID,
            prev.pid == current.pid && prevWin == curWin && !sameBrowserTabStillActive
        {
            return .keepArmedNoOverlay
        }

        return .snapTo(prev)
    }

    /// True when two snapshots in the same browser window represent the same tab/document.
    static func sameTab(remembered: RememberedTarget, current: FocusObservation) -> Bool {
        if let rHost = remembered.urlHost, let cHost = current.urlHost {
            if rHost.caseInsensitiveCompare(cHost) != .orderedSame {
                return false
            }
        } else if (remembered.urlHost != nil) != (current.urlHost != nil) {
            return false
        }
        if let rTitle = remembered.windowTitle, let cTitle = current.windowTitle,
            remembered.urlHost == nil && current.urlHost == nil
        {
            return rTitle == cTitle
        }
        return true
    }
}

/// Geometry helpers for converting AX top-left coordinates to Cocoa bottom-left screen
/// coordinates and positioning the circling/beading border cleanly around any box.
enum SnapRectConverter {
    static let ringOutset: CGFloat = 4
    static let glowHaloPadding: CGFloat = 14
    static let cornerRadius: CGFloat = 10

    /// Convert global Quartz top-left coordinates (`AXPosition`/`AXSize`) into global Cocoa
    /// bottom-left coordinates using the primary screen's height (main display `minY == 0`).
    static func cocoaRect(fromAXRect axRect: CGRect, primaryScreenHeight: CGFloat) -> CGRect {
        CGRect(
            x: axRect.origin.x,
            y: primaryScreenHeight - (axRect.origin.y + axRect.height),
            width: axRect.width,
            height: axRect.height
        )
    }

    /// Panel frame in Cocoa coordinates enclosing the target rect plus glow margin,
    /// clamped inside the owning screen so edges never drift off-display.
    static func overlayPanelFrame(
        forCocoaTarget target: CGRect,
        screenBounds: CGRect?
    ) -> CGRect {
        let padded = target.insetBy(dx: -(ringOutset + glowHaloPadding), dy: -(ringOutset + glowHaloPadding))
        guard let screenBounds, !screenBounds.isEmpty else { return padded }
        let clampedX = max(screenBounds.minX, min(padded.minX, screenBounds.maxX - padded.width))
        let clampedY = max(screenBounds.minY, min(padded.minY, screenBounds.maxY - padded.height))
        let clampedW = min(padded.width, screenBounds.width)
        let clampedH = min(padded.height, screenBounds.height)
        return CGRect(x: clampedX, y: clampedY, width: clampedW, height: clampedH)
    }
}

/// Pure parametric geometry for the clockwise orbiting comet & beading highlight along a
/// rounded rectangle border so tests can validate continuity across all platforms.
struct SnapBeadFrame: Equatable {
    let headPoint: CGPoint
    let beadPoints: [CGPoint]
    let trailPoints: [CGPoint]
}

enum SnapRingGeometry {
    /// Sample a point at normalized perimeter fraction `u` (`0 ..< 1`, wrapping smoothly)
    /// going clockwise starting from the top edge center.
    static func pointOnRoundedRect(_ rect: CGRect, cornerRadius rawRadius: CGFloat, fraction rawU: CGFloat)
        -> CGPoint
    {
        let u = ((rawU.truncatingRemainder(dividingBy: 1)) + 1).truncatingRemainder(dividingBy: 1)
        let w = max(1, rect.width)
        let h = max(1, rect.height)
        let r = min(max(0, rawRadius), min(w, h) / 2)

        let flatW = max(0, w - 2 * r)
        let flatH = max(0, h - 2 * r)
        let quarterArc = 0.5 * .pi * r
        let perimeter = max(1e-3, 2 * flatW + 2 * flatH + 4 * quarterArc)

        var dist = u * perimeter
        let minX = rect.minX
        let maxX = rect.maxX
        let minY = rect.minY
        let maxY = rect.maxY

        // Segment 0: top-right half horizontal (midTop -> topRight corner start)
        let halfTop = flatW / 2
        if dist <= halfTop {
            return CGPoint(x: rect.midX + dist, y: minY)
        }
        dist -= halfTop

        // Segment 1: top-right corner arc (-pi/2 -> 0)
        if dist <= quarterArc && r > 0 {
            let theta = -0.5 * .pi + (dist / quarterArc) * (0.5 * .pi)
            return CGPoint(x: maxX - r + cos(theta) * r, y: minY + r + sin(theta) * r)
        }
        dist -= quarterArc

        // Segment 2: right vertical edge (downward in flipped coords)
        if dist <= flatH {
            return CGPoint(x: maxX, y: minY + r + dist)
        }
        dist -= flatH

        // Segment 3: bottom-right corner arc (0 -> pi/2)
        if dist <= quarterArc && r > 0 {
            let theta = (dist / quarterArc) * (0.5 * .pi)
            return CGPoint(x: maxX - r + cos(theta) * r, y: maxY - r + sin(theta) * r)
        }
        dist -= quarterArc

        // Segment 4: bottom horizontal edge (right -> left)
        if dist <= flatW {
            return CGPoint(x: maxX - r - dist, y: maxY)
        }
        dist -= flatW

        // Segment 5: bottom-left corner arc (pi/2 -> pi)
        if dist <= quarterArc && r > 0 {
            let theta = 0.5 * .pi + (dist / quarterArc) * (0.5 * .pi)
            return CGPoint(x: minX + r + cos(theta) * r, y: maxY - r + sin(theta) * r)
        }
        dist -= quarterArc

        // Segment 6: left vertical edge (upward)
        if dist <= flatH {
            return CGPoint(x: minX, y: maxY - r - dist)
        }
        dist -= flatH

        // Segment 7: top-left corner arc (pi -> 3pi/2)
        if dist <= quarterArc && r > 0 {
            let theta = .pi + (dist / quarterArc) * (0.5 * .pi)
            return CGPoint(x: minX + r + cos(theta) * r, y: minY + r + sin(theta) * r)
        }
        dist -= quarterArc

        // Segment 8: top-left half horizontal (topLeft corner end -> midTop)
        return CGPoint(x: minX + r + min(halfTop, dist), y: minY)
    }

    static func beadFrame(
        in rect: CGRect,
        cornerRadius: CGFloat,
        phase: CGFloat,
        trailSteps: Int = 18,
        beadCount: Int = 3
    ) -> SnapBeadFrame {
        let head = pointOnRoundedRect(rect, cornerRadius: cornerRadius, fraction: phase)
        let arcSpan: CGFloat = 0.16
        let trail = (1...trailSteps).map { step in
            let frac = phase - (CGFloat(step) / CGFloat(trailSteps)) * arcSpan
            return pointOnRoundedRect(rect, cornerRadius: cornerRadius, fraction: frac)
        }
        let beads = (0..<beadCount).map { i in
            let frac = phase - CGFloat(i) * 0.032
            return pointOnRoundedRect(rect, cornerRadius: cornerRadius, fraction: frac)
        }
        return SnapBeadFrame(headPoint: head, beadPoints: beads, trailPoints: trail)
    }
}

// MARK: - Live Accessibility Probe + Restorer (macOS)

struct LiveSnapTarget {
    let remembered: RememberedTarget
    let element: AXUIElement
    let windowElement: AXUIElement?
    let snapshot: TextboxSnapshot
}

enum MacTargetSnapProbe {
    static let interactiveEditableRoles: Set<String> = [
        kAXTextFieldRole as String,
        kAXTextAreaRole as String,
        kAXComboBoxRole as String,
        "AXSearchField",
    ]

    static func classifyFocusedElement(
        element: AXUIElement,
        bundleID: String?,
        isBrowser: Bool
    ) -> (kind: SnapControlKind, snapshot: TextboxSnapshot, rectAX: CGRect?, window: AXUIElement?, windowID: UInt32?) {
        let snapshot = TextboxAccess.snapshot(of: element)
        if snapshot.isSecure {
            return (.secure, snapshot, nil, nil, nil)
        }
        let rectAX = frame(of: element)
        let window = windowElement(of: element)
        let windowID = window.flatMap { LiveAccessibilityTree().windowID(of: $0) }
        let role = snapshot.role ?? ""

        let isExplicitTextRole = interactiveEditableRoles.contains(role)
        let editableAttr = boolAttribute(element, "AXEditable") ?? false
        let valueSettable = isAttributeSettable(element, kAXValueAttribute as String)
        let rangeSettable = isAttributeSettable(element, kAXSelectedTextRangeAttribute as String)

        let kind: SnapControlKind
        if isExplicitTextRole || editableAttr || valueSettable
            || (role == kAXGroupRole as String && rangeSettable)
        {
            kind = .textInput
        } else if TargetSnapPolicy.isTerminalOrEditor(bundleID) {
            kind = (rectAX?.width ?? 0) >= 80 && (rectAX?.height ?? 0) >= 32
                ? .terminalOrEditor : .otherNonEditable
        } else if isBrowser {
            kind = .nonEditableBrowser
        } else {
            kind = .otherNonEditable
        }
        return (kind, snapshot, rectAX, window, windowID)
    }

    static func liveFrame(of target: LiveSnapTarget) -> CGRect? {
        if let r = frame(of: target.element), TargetSnapPolicy.isValidTargetRect(r) {
            // If a window frame is available, ensure a web control didn't detach far outside its window.
            if let w = target.windowElement, let wf = frame(of: w), TargetSnapPolicy.isValidTargetRect(wf) {
                let clipped = r.intersection(wf.insetBy(dx: -8, dy: -8))
                if TargetSnapPolicy.isValidTargetRect(clipped) {
                    return clipped
                }
                return nil
            }
            return r
        }
        return nil
    }

    static func isWindowOpen(pid: pid_t, windowID: UInt32?) -> Bool {
        if let app = NSRunningApplication(processIdentifier: pid), app.isTerminated {
            return false
        }
        guard let windowID else { return true }
        guard let list = CGWindowListCopyWindowInfo(
            [.optionIncludingWindow], windowID) as? [[String: Any]],
            !list.isEmpty
        else { return false }
        return true
    }

    /// Bring `target`'s owning app and window forward and re-focus its text element
    /// so Command-V places text inside it even if focus was elsewhere.
    static func restoreFocus(to target: LiveSnapTarget) -> Bool {
        guard let app = NSRunningApplication(processIdentifier: target.remembered.pid),
            !app.isTerminated
        else { return false }
        if NSWorkspace.shared.frontmostApplication?.processIdentifier != target.remembered.pid {
            app.activate()
            RunLoop.current.run(until: Date().addingTimeInterval(0.06))
        }
        if let window = target.windowElement {
            AXUIElementSetMessagingTimeout(window, TextboxAccess.messagingTimeout)
            AXUIElementSetAttributeValue(window, kAXMainAttribute as CFString, kCFBooleanTrue)
            AXUIElementPerformAction(window, kAXRaiseAction as CFString)
        }
        AXUIElementSetMessagingTimeout(target.element, TextboxAccess.messagingTimeout)
        _ = AXUIElementSetAttributeValue(
            target.element, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        RunLoop.current.run(until: Date().addingTimeInterval(0.03))
        if TextboxAccess.isFocused(target.element) {
            restoreSelectionIfUnchanged(target)
            return true
        }
        // Chromium/Electron web inputs sometimes need AXPress after activation to focus.
        _ = AXUIElementPerformAction(target.element, kAXPressAction as CFString)
        RunLoop.current.run(until: Date().addingTimeInterval(0.03))
        restoreSelectionIfUnchanged(target)
        return TextboxAccess.isFocused(target.element)
            || NSWorkspace.shared.frontmostApplication?.processIdentifier == target.remembered.pid
    }

    private static func restoreSelectionIfUnchanged(_ target: LiveSnapTarget) {
        guard let savedRange = target.remembered.selectedRange,
            let savedValue = target.snapshot.value,
            case let (currentValue?, false) = TextboxAccess.readValue(target.element),
            currentValue == savedValue
        else { return }
        var cfRange = CFRange(location: savedRange.location, length: savedRange.length)
        if let axRange = AXValueCreate(.cfRange, &cfRange) {
            AXUIElementSetAttributeValue(
                target.element, kAXSelectedTextRangeAttribute as CFString, axRange)
        }
    }

    private static func frame(of element: AXUIElement) -> CGRect? {
        AXUIElementSetMessagingTimeout(element, TextboxAccess.messagingTimeout)
        var posRef: CFTypeRef?
        var sizeRef: CFTypeRef?
        guard
            AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &posRef)
                == .success,
            AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &sizeRef)
                == .success,
            let posRef, let sizeRef,
            CFGetTypeID(posRef) == AXValueGetTypeID(),
            CFGetTypeID(sizeRef) == AXValueGetTypeID()
        else { return nil }
        var origin = CGPoint.zero
        var extent = CGSize.zero
        guard AXValueGetValue(unsafeBitCast(posRef, to: AXValue.self), .cgPoint, &origin),
            AXValueGetValue(unsafeBitCast(sizeRef, to: AXValue.self), .cgSize, &extent)
        else { return nil }
        return CGRect(origin: origin, size: extent)
    }

    private static func windowElement(of element: AXUIElement) -> AXUIElement? {
        AXUIElementSetMessagingTimeout(element, TextboxAccess.messagingTimeout)
        var winRef: CFTypeRef?
        guard
            AXUIElementCopyAttributeValue(element, kAXWindowAttribute as CFString, &winRef)
                == .success,
            let winRef, CFGetTypeID(winRef) == AXUIElementGetTypeID()
        else { return nil }
        return unsafeBitCast(winRef, to: AXUIElement.self)
    }

    private static func boolAttribute(_ element: AXUIElement, _ attr: String) -> Bool? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attr as CFString, &ref) == .success,
            let number = ref as? NSNumber
        else { return nil }
        return number.boolValue
    }

    private static func isAttributeSettable(_ element: AXUIElement, _ attr: String) -> Bool {
        var settable: DarwinBoolean = false
        let err = AXUIElementIsAttributeSettable(element, attr as CFString, &settable)
        return err == .success && settable.boolValue
    }
}

// MARK: - Circling / Beading Ember Highlight Overlay (macOS)

@MainActor
final class SnapRingModel: ObservableObject {
    @Published var targetRectInPanel: CGRect = .zero
    @Published var opacity: Double = 0
    @Published var isPulsingPaste: Bool = false
    @Published var reduceMotion: Bool = false
}

struct SnapRingView: View {
    @ObservedObject var model: SnapRingModel

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: model.opacity <= 0.01)) {
            context in
            Canvas { ctx, _ in
                let box = model.targetRectInPanel.insetBy(
                    dx: -SnapRectConverter.ringOutset, dy: -SnapRectConverter.ringOutset)
                guard box.width > 4, box.height > 4 else { return }

                let alpha = model.opacity
                let r = min(SnapRectConverter.cornerRadius, min(box.width, box.height) / 3)
                let outline = Path(roundedRect: box, cornerRadius: r)
                let emberBase = Color(red: 0.91, green: 0.41, blue: 0.17)
                let emberBright = Color(red: 0.98, green: 0.62, blue: 0.34)
                let emberCore = Color(red: 1.0, green: 0.88, blue: 0.72)

                // Subtle warm outer glow
                ctx.stroke(
                    outline,
                    with: .color(emberBase.opacity((model.isPulsingPaste ? 0.45 : 0.22) * alpha)),
                    lineWidth: model.isPulsingPaste ? 6.0 : 4.0)
                // Crisp inner frame
                ctx.stroke(
                    outline,
                    with: .color(emberBright.opacity((model.isPulsingPaste ? 0.95 : 0.48) * alpha)),
                    lineWidth: 1.5)

                let t = context.date.timeIntervalSinceReferenceDate
                let phase: CGFloat =
                    model.reduceMotion
                    ? 0.0
                    : CGFloat((t / 2.2).truncatingRemainder(dividingBy: 1.0))

                if model.reduceMotion {
                    for cornerU in [0.0, 0.25, 0.5, 0.75] {
                        let p = SnapRingGeometry.pointOnRoundedRect(
                            box, cornerRadius: r, fraction: cornerU)
                        let dot = CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)
                        ctx.fill(Path(ellipseIn: dot), with: .color(emberBright.opacity(0.9 * alpha)))
                    }
                    return
                }

                // Smooth clockwise circling comet trail + luminous leading beads
                let frame = SnapRingGeometry.beadFrame(
                    in: box, cornerRadius: r, phase: phase, trailSteps: 20, beadCount: 4)
                var prev = frame.headPoint
                for (idx, pt) in frame.trailPoints.enumerated() {
                    let decay = max(0, 1.0 - Double(idx) / Double(frame.trailPoints.count))
                    var seg = Path()
                    seg.move(to: prev)
                    seg.addLine(to: pt)
                    ctx.stroke(
                        seg,
                        with: .color(emberBright.opacity(0.85 * decay * decay * alpha)),
                        style: StrokeStyle(lineWidth: CGFloat(1.4 + 1.8 * decay), lineCap: .round))
                    prev = pt
                }
                for (idx, bead) in frame.beadPoints.enumerated() {
                    let decay = 1.0 - Double(idx) * 0.22
                    let radius = CGFloat(idx == 0 ? 3.2 : (2.6 - Double(idx) * 0.35))
                    let haloRect = CGRect(
                        x: bead.x - radius * 2.1, y: bead.y - radius * 2.1,
                        width: radius * 4.2, height: radius * 4.2)
                    ctx.fill(
                        Path(ellipseIn: haloRect),
                        with: .color(emberBase.opacity(0.32 * decay * alpha)))
                    let dotRect = CGRect(
                        x: bead.x - radius, y: bead.y - radius,
                        width: radius * 2, height: radius * 2)
                    let fillColor = idx == 0 ? emberCore : emberBright
                    ctx.fill(Path(ellipseIn: dotRect), with: .color(fillColor.opacity(decay * alpha)))
                }
            }
        }
        .allowsHitTesting(false)
    }
}

final class SnapRingPanel: NSPanel {
    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(
            contentRect: NSRect(x: 0, y: 0, width: 200, height: 80),
            styleMask: [.borderless, .nonactivatingPanel, .fullSizeContentView],
            backing: .buffered,
            defer: true
        )
        isFloatingPanel = true
        level = .floating
        hidesOnDeactivate = false
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        isMovableByWindowBackground = false
        backgroundColor = .clear
        isOpaque = false
        hasShadow = false
        ignoresMouseEvents = true
        appearance = NSAppearance(named: .darkAqua)
    }
}

@MainActor
final class TargetSnapController {
    private let isDeniedTarget: (String?, String?) -> Bool
    private var liveTarget: LiveSnapTarget?
    private var activePassSnapTarget: LiveSnapTarget?
    private var panel: SnapRingPanel?
    private let model = SnapRingModel()
    private var previewDismissWork: DispatchWorkItem?
    private var pastePulseWork: DispatchWorkItem?
    private var activationObserver: NSObjectProtocol?
    private var mouseMonitor: Any?
    private var probeGeneration = 0
    var onSnapChanged: ((RememberedTarget?) -> Void)?
    var isDictating: (() -> Bool)?

    init(isDeniedTarget: @escaping (String?, String?) -> Bool) {
        self.isDeniedTarget = isDeniedTarget
    }

    func startObserving() {
        guard activationObserver == nil,
            ProcessInfo.processInfo.environment["PHONON_UI_DEMO"] == nil
        else { return }
        activationObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.scheduleProbe(delay: 0.08, duringDictation: self.isDictating?() ?? false)
            }
        }
        mouseMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseUp]) {
            [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                self.scheduleProbe(delay: 0.08, duringDictation: self.isDictating?() ?? false)
            }
        }
    }

    func stopObserving() {
        if let activationObserver {
            NSWorkspace.shared.notificationCenter.removeObserver(activationObserver)
            self.activationObserver = nil
        }
        if let mouseMonitor {
            NSEvent.removeMonitor(mouseMonitor)
            self.mouseMonitor = nil
        }
        hideOverlay()
    }

    /// Trigger an immediate probe when a click occurs during recording or app switch.
    func scheduleProbe(delay: TimeInterval, duringDictation: Bool) {
        guard AXIsProcessTrusted() else { return }
        probeGeneration += 1
        let gen = probeGeneration
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, self.probeGeneration == gen else { return }
            self.probeCurrentFocus(isDictating: duringDictation)
        }
    }

    /// Synchronous decision at dictation key-down: returns a snapped target if the frontmost
    /// app is a browser with no editable box focused and we hold a live remembered textbox.
    func resolveForDictationStart() -> LiveSnapTarget? {
        guard AXIsProcessTrusted() else { return nil }
        let snap = probeSync()
        if let snap {
            activePassSnapTarget = snap
            showOverlay(for: snap, autoDismissPreview: false)
            return snap
        }
        activePassSnapTarget = nil
        return nil
    }

    /// Current snapped target for an active pass (if the user clicked onto a browser before
    /// or during recording).
    var snappedTargetForActivePass: LiveSnapTarget? { activePassSnapTarget }

    /// Called right before `Typer.emit` when a dictation is about to paste.
    /// Returns the target `NSRunningApplication` and refreshed `TextboxContext` if snapped.
    func prepareForPaste() -> (targetApp: NSRunningApplication?, textbox: TextboxContext?, editSnapshot: PrePasteSnapshot?, snappedRectAX: CGRect?) {
        guard let snapped = activePassSnapTarget else {
            return (nil, nil, nil, nil)
        }
        let ok = MacTargetSnapProbe.restoreFocus(to: snapped)
        guard ok else {
            activePassSnapTarget = nil
            hideOverlay()
            return (nil, nil, nil, nil)
        }
        let freshSnapshot = TextboxAccess.snapshot(of: snapped.element)
        let tb = (freshSnapshot.value != nil && freshSnapshot.selection != nil)
            ? TextboxContext.around(value: freshSnapshot.value!, selection: freshSnapshot.selection!)
                .sanitized(bundleID: snapped.remembered.bundleID)
            : snapped.snapshot.value.flatMap { v in
                snapped.snapshot.selection.flatMap { sel in
                    TextboxContext.around(value: v, selection: sel)
                        .sanitized(bundleID: snapped.remembered.bundleID)
                }
            }
        let editSnap: PrePasteSnapshot? =
            (freshSnapshot.value ?? snapped.snapshot.value).map { val in
                PrePasteSnapshot(
                    element: snapped.element,
                    pid: snapped.remembered.pid,
                    value: val,
                    selection: freshSnapshot.selection
                        ?? snapped.remembered.selectedRange
                        ?? NSRange(location: (val as NSString).length, length: 0)
                )
            }
        let app = NSRunningApplication(processIdentifier: snapped.remembered.pid)
        return (app, tb, editSnap, MacTargetSnapProbe.liveFrame(of: snapped) ?? snapped.remembered.rectAX)
    }

    func didFinishPaste(succeeded: Bool) {
        defer { activePassSnapTarget = nil }
        guard succeeded, activePassSnapTarget != nil else {
            hideOverlay()
            return
        }
        pastePulseWork?.cancel()
        model.isPulsingPaste = true
        let work = DispatchWorkItem { [weak self] in
            self?.model.isPulsingPaste = false
            self?.hideOverlay()
        }
        pastePulseWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.45, execute: work)
    }

    func cancelActivePassSnap() {
        activePassSnapTarget = nil
        hideOverlay()
    }

    func probeCurrentFocus(isDictating: Bool) {
        if let snapped = probeSync() {
            if isDictating {
                activePassSnapTarget = snapped
                showOverlay(for: snapped, autoDismissPreview: false)
            } else {
                showOverlay(for: snapped, autoDismissPreview: true)
            }
        } else if activePassSnapTarget == nil {
            hideOverlay()
        }
    }

    private func probeSync() -> LiveSnapTarget? {
        let ownPID = ProcessInfo.processInfo.processIdentifier
        guard let front = NSWorkspace.shared.frontmostApplication else { return nil }
        let isOwn = front.processIdentifier == ownPID
        let bundleID = ContextPolicy.appIdentifier(
            bundleID: front.bundleIdentifier,
            executableName: front.executableURL?.lastPathComponent ?? front.localizedName)
        let isBrowser = ContextPolicy.isBrowser(bundleID)
        let now = ProcessInfo.processInfo.systemUptime

        if isOwn {
            return activePassSnapTarget
        }
        guard let focused = TextboxAccess.focusedElement() else {
            let obs = FocusObservation(
                pid: front.processIdentifier, bundleID: bundleID, appName: front.localizedName,
                windowID: nil, windowTitle: nil, urlHost: nil,
                isBrowser: isBrowser, isDenied: isDeniedTarget(bundleID, nil),
                isOwnProcess: false, controlKind: isBrowser ? .nonEditableBrowser : .otherNonEditable,
                rectAX: nil, observedAt: now)
            return applyObservation(obs, element: nil, window: nil, snapshot: nil)
        }

        if isBrowser {
            TextboxAccess.enableManualAccessibility(pid: front.processIdentifier)
        }
        let info = MacTargetSnapProbe.classifyFocusedElement(
            element: focused, bundleID: bundleID, isBrowser: isBrowser)
        let url = isBrowser ? BrowserPage.focusedPage(pid: front.processIdentifier).url : nil
        let host = BrowserPage.pageHost(url)
        let winTitle =
            info.window.flatMap { TextboxAccess.string($0, kAXTitleAttribute as String) }
            ?? TextboxAccess.focusedWindowTitle(pid: front.processIdentifier)
        let denied = isDeniedTarget(bundleID, host)

        let obs = FocusObservation(
            pid: front.processIdentifier, bundleID: bundleID, appName: front.localizedName,
            windowID: info.windowID, windowTitle: winTitle, urlHost: host,
            isBrowser: isBrowser, isDenied: denied, isOwnProcess: false,
            controlKind: info.kind, rectAX: info.rectAX, observedAt: now)
        return applyObservation(obs, element: focused, window: info.window, snapshot: info.snapshot)
    }

    private func applyObservation(
        _ obs: FocusObservation,
        element: AXUIElement?,
        window: AXUIElement?,
        snapshot: TextboxSnapshot?
    ) -> LiveSnapTarget? {
        let stillAlive: Bool
        let sameTab: Bool
        if let prev = liveTarget {
            stillAlive =
                MacTargetSnapProbe.isWindowOpen(pid: prev.remembered.pid, windowID: prev.remembered.windowID)
                && (MacTargetSnapProbe.liveFrame(of: prev) != nil)
            sameTab = TargetSnapPolicy.sameTab(remembered: prev.remembered, current: obs)
        } else {
            stillAlive = false
            sameTab = false
        }

        switch TargetSnapPolicy.evaluate(
            current: obs,
            remembered: liveTarget?.remembered,
            rememberedStillAlive: stillAlive,
            sameBrowserTabStillActive: sameTab)
        {
        case let .rememberCurrent(target):
            if let element, let snapshot {
                let enriched = RememberedTarget(
                    id: target.id, pid: target.pid, bundleID: target.bundleID,
                    appName: target.appName, windowID: target.windowID,
                    windowTitle: target.windowTitle, urlHost: target.urlHost,
                    kind: target.kind, rectAX: target.rectAX,
                    selectedRange: snapshot.selection, capturedAt: target.capturedAt)
                liveTarget = LiveSnapTarget(
                    remembered: enriched, element: element, windowElement: window, snapshot: snapshot)
                onSnapChanged?(nil)
            }
            return nil
        case .snapTo:
            guard let prev = liveTarget else { return nil }
            onSnapChanged?(prev.remembered)
            return prev
        case .keepArmedNoOverlay:
            return nil
        case .clear:
            liveTarget = nil
            activePassSnapTarget = nil
            onSnapChanged?(nil)
            return nil
        }
    }

    private func showOverlay(for target: LiveSnapTarget, autoDismissPreview: Bool) {
        let axRect = MacTargetSnapProbe.liveFrame(of: target) ?? target.remembered.rectAX
        guard TargetSnapPolicy.isValidTargetRect(axRect) else { return }

        let primaryH = NSScreen.screens.first?.frame.height ?? 0
        guard primaryH > 0 else { return }
        let cocoaTarget = SnapRectConverter.cocoaRect(fromAXRect: axRect, primaryScreenHeight: primaryH)
        let owningScreen =
            NSScreen.screens.first { $0.frame.intersects(cocoaTarget) } ?? NSScreen.main
        let panelFrame = SnapRectConverter.overlayPanelFrame(
            forCocoaTarget: cocoaTarget, screenBounds: owningScreen?.frame)

        let p = panel ?? {
            let created = SnapRingPanel()
            let host = NSHostingView(rootView: SnapRingView(model: model))
            host.frame = created.contentView?.bounds ?? .zero
            host.autoresizingMask = [.width, .height]
            created.contentView = host
            panel = created
            return created
        }()

        // Target rect inside panel's SwiftUI top-left coordinate space.
        let innerX = cocoaTarget.minX - panelFrame.minX
        let innerY = panelFrame.maxY - cocoaTarget.maxY
        model.targetRectInPanel = CGRect(
            x: innerX, y: innerY, width: cocoaTarget.width, height: cocoaTarget.height)
        model.reduceMotion = PillState.systemWantsStillLight
        model.isPulsingPaste = false
        model.opacity = 1.0

        p.setFrame(panelFrame, display: true)
        p.orderFrontRegardless()

        previewDismissWork?.cancel()
        if autoDismissPreview {
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.activePassSnapTarget == nil else { return }
                self.hideOverlay()
            }
            previewDismissWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 3.5, execute: work)
        }
    }

    func hideOverlay() {
        previewDismissWork?.cancel()
        previewDismissWork = nil
        pastePulseWork?.cancel()
        pastePulseWork = nil
        model.opacity = 0
        panel?.orderOut(nil)
    }
}
