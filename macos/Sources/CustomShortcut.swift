import Carbon.HIToolbox
import CoreGraphics
import Foundation

/// A dictation key the user picked in Settings (`shortcut_mode` "custom"): any single key,
/// a modifier on its own (Left and Right told apart), or a modifier+key chord.
struct CustomShortcut: Codable, Equatable, Sendable {
    var keyCode: Int
    /// Required modifiers, `CustomShortcut.canonicalModifiers`; 0 for a standalone modifier.
    var modifiers: UInt64
    /// A modifier key on its own (Right Command, Caps Lock, Globe), heard as flags-changed.
    var isModifier: Bool
    var label: String

    enum CodingKeys: String, CodingKey {
        case keyCode = "key_code"
        case modifiers
        case isModifier = "is_modifier"
        case label
    }

    init(keyCode: Int, modifiers: UInt64, isModifier: Bool, label: String? = nil) {
        self.keyCode = keyCode
        self.isModifier = isModifier
        let mods = isModifier ? 0 : Self.canonicalModifiers(modifiers, keyCode: keyCode)
        self.modifiers = mods
        self.label = label
            ?? Self.buildLabel(keyCode: keyCode, modifiers: mods, isModifier: isModifier)
    }

    // MARK: Flags

    static let shift = CGEventFlags.maskShift.rawValue  // 0x20000
    static let control = CGEventFlags.maskControl.rawValue  // 0x40000
    static let option = CGEventFlags.maskAlternate.rawValue  // 0x80000
    static let command = CGEventFlags.maskCommand.rawValue  // 0x100000
    static let fn = CGEventFlags.maskSecondaryFn.rawValue  // 0x800000
    static let alphaShift = CGEventFlags.maskAlphaShift.rawValue  // 0x10000
    static let modifierMask = shift | control | option | command | fn

    static let capsLockKeyCode = 57
    static let escapeKeyCode = 53

    /// Keys whose events carry the fn flag on their own (F-keys, arrows, the navigation
    /// cluster), so fn never counts as part of their chord.
    static let inherentFnKeyCodes: Set<Int> = [
        122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111,  // F1-F12
        105, 107, 113, 106, 64, 79, 80, 90,  // F13-F20
        123, 124, 125, 126,  // arrows
        115, 119, 116, 121, 114, 117,  // Home, End, Page Up/Down, Help, Forward Delete
    ]

    /// The chord modifiers that matter for `keyCode`: Shift, Control, Option, Command, fn.
    static func canonicalModifiers(_ flags: UInt64, keyCode: Int) -> UInt64 {
        var mods = flags & modifierMask
        if inherentFnKeyCodes.contains(keyCode) { mods &= ~fn }
        return mods
    }

    var modifiersWithoutFn: UInt64 { modifiers & ~Self.fn }

    /// Left/right-aware description of a Command, Option, Control or Shift key: the generic
    /// flag plus the IOKit device-dependent bits (`NX_DEVICE*KEYMASK`), as `RightOptionKey`.
    static func modifierDescriptor(for keyCode: Int)
        -> (flag: UInt64, deviceLeft: UInt64, deviceRight: UInt64, rightCode: Int, leftCode: Int)?
    {
        switch keyCode {
        case 54, 55: return (command, 0x08, 0x10, 54, 55)
        case 58, 61: return (option, 0x20, 0x40, 61, 58)
        case 59, 62: return (control, 0x01, 0x2000, 62, 59)
        case 56, 60: return (shift, 0x02, 0x04, 60, 56)
        default: return nil
        }
    }

    static func isGlobeKeyCode(_ keyCode: Int) -> Bool { keyCode == 63 || keyCode == 179 }

    /// Any key that reports as flags-changed and can be bound on its own.
    static func isModifierKeyCode(_ keyCode: Int) -> Bool {
        modifierDescriptor(for: keyCode) != nil || keyCode == capsLockKeyCode
            || isGlobeKeyCode(keyCode)
    }

    /// Whether the physical modifier `keyCode` reads as held in `rawFlags`. `eventKeyCode`
    /// is the key of the event, used when there are no device bits (a synthetic or
    /// remapped keyboard); any other key keeps `wasDown`.
    static func modifierHeld(
        keyCode: Int, eventKeyCode: Int, rawFlags: UInt64, wasDown: Bool
    ) -> Bool {
        guard let d = modifierDescriptor(for: keyCode) else { return false }
        guard rawFlags & d.flag != 0 else { return false }
        let isRight = keyCode == d.rightCode
        let deviceBits = rawFlags & (d.deviceLeft | d.deviceRight)
        if deviceBits != 0 {
            return rawFlags & (isRight ? d.deviceRight : d.deviceLeft) != 0
        }
        switch eventKeyCode {
        case keyCode: return true
        case isRight ? d.leftCode : d.rightCode: return false
        default: return wasDown
        }
    }

    // MARK: Labels

    static func buildLabel(keyCode: Int, modifiers: UInt64, isModifier: Bool) -> String {
        if isModifier { return modifierName(keyCode) ?? "Key \(keyCode)" }
        var prefix = ""
        if modifiers & fn != 0 { prefix += "fn " }
        if modifiers & control != 0 { prefix += "⌃" }
        if modifiers & option != 0 { prefix += "⌥" }
        if modifiers & shift != 0 { prefix += "⇧" }
        if modifiers & command != 0 { prefix += "⌘" }
        return prefix + keyName(keyCode)
    }

    static func modifierName(_ keyCode: Int) -> String? {
        switch keyCode {
        case 54: return "Right Command"
        case 55: return "Left Command"
        case 58: return "Left Option"
        case 61: return "Right Option"
        case 59: return "Left Control"
        case 62: return "Right Control"
        case 56: return "Left Shift"
        case 60: return "Right Shift"
        case 57: return "Caps Lock"
        case 63, 179: return "Globe (fn)"
        default: return nil
        }
    }

    private static let namedKeys: [Int: String] = [
        49: "Space", 36: "Return", 76: "Enter", 48: "Tab", 51: "Delete", 117: "Forward Delete",
        53: "Esc",
        122: "F1", 120: "F2", 99: "F3", 118: "F4", 96: "F5", 97: "F6", 98: "F7", 100: "F8",
        101: "F9", 109: "F10", 103: "F11", 111: "F12", 105: "F13", 107: "F14", 113: "F15",
        106: "F16", 64: "F17", 79: "F18", 80: "F19", 90: "F20",
        123: "←", 124: "→", 125: "↓", 126: "↑",
        115: "Home", 119: "End", 116: "Page Up", 121: "Page Down", 114: "Help",
        10: "§",
        65: "Keypad .", 67: "Keypad *", 69: "Keypad +", 71: "Clear", 75: "Keypad /",
        78: "Keypad -", 81: "Keypad =", 82: "Keypad 0", 83: "Keypad 1", 84: "Keypad 2",
        85: "Keypad 3", 86: "Keypad 4", 87: "Keypad 5", 88: "Keypad 6", 89: "Keypad 7",
        91: "Keypad 8", 92: "Keypad 9",
    ]

    static func keyName(_ keyCode: Int) -> String {
        if let name = namedKeys[keyCode] { return name }
        if (0...0xFFFF).contains(keyCode),
            let char = DeadKeyLabeler.label(forKeyCode: UInt16(keyCode))?
                .trimmingCharacters(in: .whitespacesAndNewlines), !char.isEmpty
        {
            return char.uppercased()
        }
        return "Key \(keyCode)"
    }

    // MARK: Secure Input fallback

    /// A chord a Carbon hotkey can carry while Secure Event Input hides key-downs from the
    /// tap. A bare key is left out: registered, it would never reach the password field.
    var carbonKeyAndModifiers: (keyCode: UInt32, modifiers: UInt32)? {
        guard !isModifier, modifiersWithoutFn != 0, keyCode >= 0 else { return nil }
        var carbon: UInt32 = 0
        if modifiers & Self.command != 0 { carbon |= UInt32(cmdKey) }
        if modifiers & Self.shift != 0 { carbon |= UInt32(shiftKey) }
        if modifiers & Self.option != 0 { carbon |= UInt32(optionKey) }
        if modifiers & Self.control != 0 { carbon |= UInt32(controlKey) }
        return (UInt32(keyCode), carbon)
    }
}

/// Turns the tap's raw events into edges of a `CustomShortcut`, and says which events to
/// keep from other apps (a bound F13 or ⌃Space must not also type). Pure; the event tap
/// owns one under a lock, since the swallow decision is made on the tap thread.
struct CustomShortcutMatcher {
    typealias Result = (edge: HoldKeyEdges.Edge, swallow: Bool)

    let shortcut: CustomShortcut
    private(set) var edges = HoldKeyEdges()
    /// The bound key went down as a match and has not come up: its repeats and its release
    /// are swallowed even after a chord modifier was let go first.
    private(set) var keyHeld = false

    init(shortcut: CustomShortcut) { self.shortcut = shortcut }

    private static let none: Result = (.none, false)

    mutating func flagsChanged(
        keyCode: Int, flags: UInt64, sessionFlags: () -> UInt64 = { 0 }
    ) -> Result {
        if shortcut.isModifier { return (modifierEdge(keyCode: keyCode, flags: flags,
            sessionFlags: sessionFlags), false) }
        // A chord whose modifier is let go ends the hold; the release reaches the OS.
        guard shortcut.modifiers != 0, edges.isDown else { return Self.none }
        let held = CustomShortcut.canonicalModifiers(flags, keyCode: shortcut.keyCode)
        guard held & shortcut.modifiers != shortcut.modifiers else { return Self.none }
        return (edges.update(pressed: false, ownKey: false), false)
    }

    mutating func keyDown(keyCode: Int, flags: UInt64, isRepeat: Bool) -> Result {
        guard !shortcut.isModifier, keyCode == shortcut.keyCode else { return Self.none }
        if isRepeat { return (.none, keyHeld || matches(flags)) }
        guard matches(flags) else { return Self.none }
        keyHeld = true
        return (edges.update(pressed: true, ownKey: true), true)
    }

    mutating func keyUp(keyCode: Int, flags: UInt64) -> Result {
        guard !shortcut.isModifier, keyCode == shortcut.keyCode else { return Self.none }
        let swallow = keyHeld || edges.isDown
        keyHeld = false
        guard edges.isDown else { return (.none, swallow) }
        return (edges.update(pressed: false, ownKey: false), swallow)
    }

    /// After the tap was off: release a key that is no longer held. `keyIsDown` is the
    /// session's key state for a non-modifier key, when the caller can read it.
    mutating func resync(heldFlags: UInt64, keyIsDown: Bool? = nil) -> Result {
        guard edges.isDown else { return Self.none }
        let stillHeld: Bool
        if shortcut.isModifier {
            stillHeld = modifierPressed(eventKeyCode: -1, flags: heldFlags, sessionFlags: { heldFlags })
        } else {
            let mods = CustomShortcut.canonicalModifiers(heldFlags, keyCode: shortcut.keyCode)
            stillHeld = mods & shortcut.modifiers == shortcut.modifiers && (keyIsDown ?? true)
            if keyIsDown == false { keyHeld = false }
        }
        guard !stillHeld else { return Self.none }
        return (edges.update(pressed: false, ownKey: false), false)
    }

    mutating func reset() {
        edges.reset()
        keyHeld = false
    }

    private func matches(_ flags: UInt64) -> Bool {
        CustomShortcut.canonicalModifiers(flags, keyCode: shortcut.keyCode) == shortcut.modifiers
    }

    private mutating func modifierEdge(
        keyCode: Int, flags: UInt64, sessionFlags: () -> UInt64
    ) -> HoldKeyEdges.Edge {
        let bound = shortcut.keyCode
        if bound == CustomShortcut.capsLockKeyCode {
            // Caps Lock reports its lock state: on starts, off stops. Only its own events
            // count, so a Shift press while it is on starts nothing.
            guard keyCode == bound else { return .none }
            return edges.update(pressed: flags & CustomShortcut.alphaShift != 0, ownKey: false)
        }
        let pressed = modifierPressed(eventKeyCode: keyCode, flags: flags, sessionFlags: sessionFlags)
        let ownKey = CustomShortcut.isGlobeKeyCode(bound)
            ? CustomShortcut.isGlobeKeyCode(keyCode) : keyCode == bound
        return edges.update(pressed: pressed, ownKey: ownKey)
    }

    /// The bound modifier is held and nothing else is (a chord with it never starts one).
    private func modifierPressed(
        eventKeyCode: Int, flags: UInt64, sessionFlags: () -> UInt64
    ) -> Bool {
        let bound = shortcut.keyCode
        if bound == CustomShortcut.capsLockKeyCode {
            return flags & CustomShortcut.alphaShift != 0
        }
        if CustomShortcut.isGlobeKeyCode(bound) {
            let onlyFn = { (f: UInt64) in
                f & CustomShortcut.modifierMask == CustomShortcut.fn
            }
            if onlyFn(flags) { return true }
            // Karabiner's 179 can arrive without the fn bit while Globe is still down.
            return eventKeyCode == 179 && onlyFn(sessionFlags())
        }
        guard let d = CustomShortcut.modifierDescriptor(for: bound) else { return false }
        guard flags & (CustomShortcut.modifierMask & ~d.flag) == 0 else { return false }
        return CustomShortcut.modifierHeld(
            keyCode: bound, eventKeyCode: eventKeyCode, rawFlags: flags, wasDown: edges.isDown)
    }
}

/// What Settings hears while it waits for "Press any key…". Pure, so the capture rules
/// (Esc cancels, a lone modifier pressed and released binds that modifier) are tested.
struct ShortcutRecorder {
    enum Outcome: Equatable {
        case pending
        case cancel
        case capture(CustomShortcut)
    }

    /// A lone modifier that went down with nothing else held.
    private(set) var candidate: Int?
    /// More than one modifier went down: the user is building a chord, so wait for a key.
    private var chording = false

    mutating func keyDown(keyCode: Int, flags: UInt64) -> Outcome {
        let mods = flags & CustomShortcut.modifierMask
        if keyCode == CustomShortcut.escapeKeyCode && mods & ~CustomShortcut.fn == 0 {
            return .cancel
        }
        // Karabiner's Globe key-down is the modifier's own event, not a chord key.
        if CustomShortcut.isGlobeKeyCode(keyCode) { return .pending }
        return .capture(CustomShortcut(keyCode: keyCode, modifiers: flags, isModifier: false))
    }

    mutating func flagsChanged(keyCode: Int, flags: UInt64) -> Outcome {
        if keyCode == CustomShortcut.capsLockKeyCode {
            return .capture(CustomShortcut(keyCode: keyCode, modifiers: 0, isModifier: true))
        }
        guard CustomShortcut.isModifierKeyCode(keyCode) else { return .pending }
        let held = Self.isHeld(keyCode: keyCode, flags: flags)
        let anyHeld = flags & CustomShortcut.modifierMask != 0
        if held {
            if candidate == nil && !chording && Self.onlyThisHeld(keyCode: keyCode, flags: flags) {
                candidate = keyCode
            } else if candidate != keyCode {
                candidate = nil
                chording = true
            }
            return .pending
        }
        if !anyHeld {
            defer { candidate = nil; chording = false }
            if let candidate, Self.sameKey(candidate, keyCode), !chording {
                return .capture(CustomShortcut(keyCode: candidate, modifiers: 0, isModifier: true))
            }
        }
        return .pending
    }

    private static func sameKey(_ a: Int, _ b: Int) -> Bool {
        a == b || (CustomShortcut.isGlobeKeyCode(a) && CustomShortcut.isGlobeKeyCode(b))
    }

    private static func isHeld(keyCode: Int, flags: UInt64) -> Bool {
        if CustomShortcut.isGlobeKeyCode(keyCode) { return flags & CustomShortcut.fn != 0 }
        return CustomShortcut.modifierHeld(
            keyCode: keyCode, eventKeyCode: keyCode, rawFlags: flags, wasDown: false)
    }

    private static func onlyThisHeld(keyCode: Int, flags: UInt64) -> Bool {
        let mods = flags & CustomShortcut.modifierMask
        if CustomShortcut.isGlobeKeyCode(keyCode) { return mods == CustomShortcut.fn }
        guard let d = CustomShortcut.modifierDescriptor(for: keyCode) else { return false }
        guard mods == d.flag else { return false }
        // Both sides of the same modifier down is a chord too.
        let deviceBits = flags & (d.deviceLeft | d.deviceRight)
        return deviceBits != (d.deviceLeft | d.deviceRight)
    }
}
