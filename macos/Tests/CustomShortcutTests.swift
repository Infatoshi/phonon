import XCTest

@testable import PhononBar

/// "Allow binding to any key": the matcher, the recorder, labels, settings and policy.
final class CustomShortcutTests: XCTestCase {
    private let shift: UInt64 = 0x20000
    private let control: UInt64 = 0x40000
    private let option: UInt64 = 0x80000
    private let command: UInt64 = 0x100000
    private let fn: UInt64 = 0x800000
    private let caps: UInt64 = 0x10000

    private let f13 = CustomShortcut(keyCode: 105, modifiers: 0, isModifier: false)
    private var ctrlSpace: CustomShortcut {
        CustomShortcut(keyCode: 49, modifiers: control, isModifier: false)
    }
    private let rightCommand = CustomShortcut(keyCode: 54, modifiers: 0, isModifier: true)
    private let leftCommand = CustomShortcut(keyCode: 55, modifiers: 0, isModifier: true)

    // MARK: Labels

    func testModifierLabelsNameThePhysicalKey() {
        let names: [Int: String] = [
            54: "Right Command", 55: "Left Command", 58: "Left Option", 61: "Right Option",
            59: "Left Control", 62: "Right Control", 56: "Left Shift", 60: "Right Shift",
            57: "Caps Lock", 63: "Globe (fn)", 179: "Globe (fn)",
        ]
        for (code, name) in names {
            XCTAssertEqual(
                CustomShortcut.buildLabel(keyCode: code, modifiers: 0, isModifier: true), name)
        }
    }

    func testKeyLabels() {
        XCTAssertEqual(f13.label, "F13")
        XCTAssertEqual(ctrlSpace.label, "⌃Space")
        XCTAssertEqual(
            CustomShortcut(keyCode: 49, modifiers: control | option | shift | command,
                isModifier: false).label,
            "⌃⌥⇧⌘Space")
        XCTAssertEqual(CustomShortcut.buildLabel(keyCode: 90, modifiers: 0, isModifier: false), "F20")
        XCTAssertEqual(CustomShortcut.buildLabel(keyCode: 48, modifiers: 0, isModifier: false), "Tab")
        XCTAssertEqual(CustomShortcut.buildLabel(keyCode: 53, modifiers: 0, isModifier: false), "Esc")
        XCTAssertEqual(CustomShortcut.buildLabel(keyCode: 10, modifiers: 0, isModifier: false), "§")
        XCTAssertEqual(
            CustomShortcut.buildLabel(keyCode: 83, modifiers: 0, isModifier: false), "Keypad 1")
        XCTAssertEqual(CustomShortcut.buildLabel(keyCode: 999, modifiers: 0, isModifier: false),
            "Key 999")
    }

    /// F-keys and arrows carry the fn flag on their own; it is not part of their chord.
    func testInherentFnIsDroppedFromFunctionKeys() {
        let f5 = CustomShortcut(keyCode: 96, modifiers: fn | command, isModifier: false)
        XCTAssertEqual(f5.modifiers, command)
        XCTAssertEqual(f5.label, "⌘F5")
        let space = CustomShortcut(keyCode: 49, modifiers: fn, isModifier: false)
        XCTAssertEqual(space.modifiers, fn)
        XCTAssertEqual(space.label, "fn Space")
    }

    func testModifierShortcutHasNoChordModifiers() {
        XCTAssertEqual(
            CustomShortcut(keyCode: 54, modifiers: command | 0x10, isModifier: true).modifiers, 0)
    }

    // MARK: Settings

    func testSettingsRoundTrip() throws {
        var settings = NativeSettings()
        settings.shortcutMode = "custom"
        settings.customShortcut = ctrlSpace
        let data = try JSONEncoder().encode(settings)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let stored = try XCTUnwrap(object["custom_shortcut"] as? [String: Any])
        XCTAssertEqual(stored["key_code"] as? Int, 49)
        XCTAssertEqual(stored["modifiers"] as? UInt64, control)
        XCTAssertEqual(stored["is_modifier"] as? Bool, false)
        XCTAssertEqual(stored["label"] as? String, "⌃Space")
        let decoded = try JSONDecoder().decode(NativeSettings.self, from: data)
        XCTAssertEqual(decoded.customShortcut, ctrlSpace)
        XCTAssertEqual(decoded.shortcutMode, "custom")
    }

    func testOlderSettingsHaveNoCustomShortcut() throws {
        let decoded = try JSONDecoder().decode(
            NativeSettings.self, from: Data(#"{"shortcut_mode": "right_option"}"#.utf8))
        XCTAssertNil(decoded.customShortcut)
        XCTAssertNil(NativeSettings().customShortcut)
        let malformed = try JSONDecoder().decode(
            NativeSettings.self, from: Data(#"{"custom_shortcut": {"key_code": "x"}}"#.utf8))
        XCTAssertNil(malformed.customShortcut)
    }

    // MARK: Policy

    func testPresetsAreUnchanged() {
        XCTAssertEqual(ShortcutPolicy.sources(for: "fn"), ["fn"])
        XCTAssertEqual(ShortcutPolicy.sources(for: "both"), ["right-option", "control-space"])
        XCTAssertEqual(
            ShortcutPolicy.sources(for: "fn", customShortcut: f13), ["fn"])
        XCTAssertFalse(ShortcutPolicy.allows(mode: "fn", source: "custom", customShortcut: f13))
    }

    func testCustomModePolicy() {
        XCTAssertTrue(ShortcutPolicy.allows(mode: "custom", source: "custom"))
        XCTAssertTrue(ShortcutPolicy.allows(mode: "custom", source: "custom", customShortcut: f13))
        XCTAssertFalse(
            ShortcutPolicy.allows(mode: "custom", source: "control-space", customShortcut: f13))
        XCTAssertTrue(ShortcutPolicy.usesHoldKey(mode: "custom", customShortcut: f13))
        XCTAssertEqual(ShortcutPolicy.holdKeyName(mode: "custom", customShortcut: f13), "F13")
        XCTAssertEqual(
            ShortcutPolicy.holdKeyName(mode: "custom", customShortcut: rightCommand),
            "Right Command")
    }

    func testCustomModeWithoutAKeyFallsBackToTheDefault() {
        XCTAssertEqual(ShortcutPolicy.sources(for: "custom", customShortcut: nil), ["fn"])
        XCTAssertTrue(ShortcutPolicy.usesHoldKey(mode: "custom", customShortcut: nil))
        XCTAssertEqual(ShortcutPolicy.holdKeyName(mode: "custom", customShortcut: nil), "Globe (fn)")
    }

    func testPermissionAttentionNamesTheCustomKey() {
        let items = PermissionAttention.items(
            inputMonitoring: false, microphone: true, accessibility: true, shortcutMode: "custom",
            globeUsageType: 2, customShortcut: f13)
        XCTAssertEqual(items, [.inputMonitoring(key: "F13")])
        XCTAssertEqual(items[0].title, "Phonon can't see the F13 key yet")
    }

    func testPermissionAttentionWarnsAboutABoundGlobeKey() {
        let globe = CustomShortcut(keyCode: 63, modifiers: 0, isModifier: true)
        XCTAssertEqual(
            PermissionAttention.items(
                inputMonitoring: true, microphone: true, accessibility: true,
                shortcutMode: "custom", globeUsageType: 2, customShortcut: globe),
            [.globeKey(action: "shows Emoji & Symbols")])
        // The stored key does not matter while a preset is picked.
        XCTAssertEqual(
            PermissionAttention.items(
                inputMonitoring: false, microphone: true, accessibility: true,
                shortcutMode: "right_option", globeUsageType: 2, customShortcut: f13),
            [.inputMonitoring(key: "Right Option")])
    }

    // MARK: Secure Input

    func testCarbonChord() {
        XCTAssertNil(f13.carbonKeyAndModifiers)
        XCTAssertNil(rightCommand.carbonKeyAndModifiers)
        let chord = try? XCTUnwrap(ctrlSpace.carbonKeyAndModifiers)
        XCTAssertEqual(chord?.keyCode, 49)
        XCTAssertEqual(chord?.modifiers, 0x1000)  // controlKey
        let cmdShift = CustomShortcut(keyCode: 40, modifiers: command | shift, isModifier: false)
        XCTAssertEqual(cmdShift.carbonKeyAndModifiers?.modifiers, 0x100 | 0x200)
    }

    func testSecureInputArmsACustomChord() {
        XCTAssertTrue(SecureInputState.usesKeyChord(mode: "custom", customShortcut: ctrlSpace))
        XCTAssertFalse(SecureInputState.usesKeyChord(mode: "custom", customShortcut: f13))
        XCTAssertTrue(
            SecureInputState.usesKeyChord(mode: "fn_and_control_space", customShortcut: f13))
        var state = SecureInputState()
        XCTAssertEqual(
            state.update(secureInput: true, mode: "custom", customShortcut: ctrlSpace).transition,
            .register)
        XCTAssertEqual(
            state.update(secureInput: false, mode: "custom", customShortcut: ctrlSpace).transition,
            .unregister)
        XCTAssertEqual(
            state.update(secureInput: true, mode: "custom", customShortcut: rightCommand).transition,
            .none)
    }

    // MARK: Matcher: regular keys

    func testBareKeyHoldSwallowsDownAndUp() {
        var m = CustomShortcutMatcher(shortcut: f13)
        var r = m.keyDown(keyCode: 105, flags: fn, isRepeat: false)
        XCTAssertEqual(r.edge, .down)
        XCTAssertTrue(r.swallow)
        r = m.keyDown(keyCode: 105, flags: fn, isRepeat: true)
        XCTAssertEqual(r.edge, .none)
        XCTAssertTrue(r.swallow)
        r = m.keyUp(keyCode: 105, flags: fn)
        XCTAssertEqual(r.edge, .up)
        XCTAssertTrue(r.swallow)
    }

    func testOtherKeysPassThrough() {
        var m = CustomShortcutMatcher(shortcut: f13)
        let r = m.keyDown(keyCode: 0, flags: 0, isRepeat: false)
        XCTAssertEqual(r.edge, .none)
        XCTAssertFalse(r.swallow)
        XCTAssertFalse(m.keyUp(keyCode: 0, flags: 0).swallow)
        XCTAssertEqual(m.flagsChanged(keyCode: 56, flags: shift | 0x02).edge, .none)
    }

    func testChordNeedsExactModifiers() {
        var m = CustomShortcutMatcher(shortcut: ctrlSpace)
        // Plain Space and ⌃⌥Space are typing, not the shortcut.
        XCTAssertFalse(m.keyDown(keyCode: 49, flags: 0, isRepeat: false).swallow)
        XCTAssertFalse(m.keyDown(keyCode: 49, flags: control | option, isRepeat: false).swallow)
        XCTAssertFalse(m.edges.isDown)
        let r = m.keyDown(keyCode: 49, flags: control | 0x01, isRepeat: false)
        XCTAssertEqual(r.edge, .down)
        XCTAssertTrue(r.swallow)
    }

    func testReleasingTheChordModifierEndsTheHoldAndReachesTheOS() {
        var m = CustomShortcutMatcher(shortcut: ctrlSpace)
        _ = m.keyDown(keyCode: 49, flags: control, isRepeat: false)
        let up = m.flagsChanged(keyCode: 59, flags: 0)
        XCTAssertEqual(up.edge, .up)
        XCTAssertFalse(up.swallow)
        // Space still held: its repeats and release stay swallowed, and stop nothing again.
        let rep = m.keyDown(keyCode: 49, flags: 0, isRepeat: true)
        XCTAssertEqual(rep.edge, .none)
        XCTAssertTrue(rep.swallow)
        let release = m.keyUp(keyCode: 49, flags: 0)
        XCTAssertEqual(release.edge, .none)
        XCTAssertTrue(release.swallow)
        XCTAssertFalse(m.keyHeld)
    }

    func testAddingAModifierToAHeldChordKeepsItDown() {
        var m = CustomShortcutMatcher(shortcut: ctrlSpace)
        _ = m.keyDown(keyCode: 49, flags: control, isRepeat: false)
        XCTAssertEqual(m.flagsChanged(keyCode: 56, flags: control | shift).edge, .none)
        XCTAssertTrue(m.edges.isDown)
    }

    func testAutorepeatNeverStartsADictation() {
        var m = CustomShortcutMatcher(shortcut: f13)
        let r = m.keyDown(keyCode: 105, flags: 0, isRepeat: true)
        XCTAssertEqual(r.edge, .none)
        XCTAssertTrue(r.swallow)
        XCTAssertFalse(m.edges.isDown)
    }

    func testLostKeyUpReadsAsRepress() {
        var m = CustomShortcutMatcher(shortcut: f13)
        _ = m.keyDown(keyCode: 105, flags: 0, isRepeat: false)
        XCTAssertEqual(m.keyDown(keyCode: 105, flags: 0, isRepeat: false).edge, .repress)
    }

    func testStrayKeyUpIsNotSwallowed() {
        var m = CustomShortcutMatcher(shortcut: f13)
        let r = m.keyUp(keyCode: 105, flags: 0)
        XCTAssertEqual(r.edge, .none)
        XCTAssertFalse(r.swallow)
    }

    func testResyncReleasesARegularKey() {
        var m = CustomShortcutMatcher(shortcut: f13)
        _ = m.keyDown(keyCode: 105, flags: 0, isRepeat: false)
        XCTAssertEqual(m.resync(heldFlags: 0, keyIsDown: true).edge, .none)
        XCTAssertEqual(m.resync(heldFlags: 0, keyIsDown: false).edge, .up)
        XCTAssertFalse(m.keyHeld)

        var chord = CustomShortcutMatcher(shortcut: ctrlSpace)
        _ = chord.keyDown(keyCode: 49, flags: control, isRepeat: false)
        XCTAssertEqual(chord.resync(heldFlags: control).edge, .none)
        XCTAssertEqual(chord.resync(heldFlags: 0).edge, .up)
        XCTAssertEqual(chord.resync(heldFlags: 0).edge, .none)
    }

    // MARK: Matcher: modifiers

    func testRightCommandHoldAndRelease() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        let down = m.flagsChanged(keyCode: 54, flags: command | 0x10)
        XCTAssertEqual(down.edge, .down)
        XCTAssertFalse(down.swallow)
        XCTAssertEqual(m.flagsChanged(keyCode: 54, flags: 0).edge, .up)
    }

    func testLeftCommandIsNotRightCommand() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        XCTAssertEqual(m.flagsChanged(keyCode: 55, flags: command | 0x08).edge, .none)
        XCTAssertEqual(m.flagsChanged(keyCode: 55, flags: 0).edge, .none)
        var left = CustomShortcutMatcher(shortcut: leftCommand)
        XCTAssertEqual(left.flagsChanged(keyCode: 54, flags: command | 0x10).edge, .none)
        XCTAssertEqual(left.flagsChanged(keyCode: 55, flags: command | 0x08).edge, .down)
    }

    func testLeftRightDeviceBitsForEveryModifier() {
        let cases: [(left: Int, right: Int, flag: UInt64, l: UInt64, r: UInt64)] = [
            (55, 54, command, 0x08, 0x10), (58, 61, option, 0x20, 0x40),
            (59, 62, control, 0x01, 0x2000), (56, 60, shift, 0x02, 0x04),
        ]
        for c in cases {
            var right = CustomShortcutMatcher(
                shortcut: CustomShortcut(keyCode: c.right, modifiers: 0, isModifier: true))
            XCTAssertEqual(right.flagsChanged(keyCode: c.left, flags: c.flag | c.l).edge, .none)
            XCTAssertEqual(right.flagsChanged(keyCode: c.right, flags: c.flag | c.l | c.r).edge, .down)
            // Left released, right still held.
            XCTAssertEqual(right.flagsChanged(keyCode: c.left, flags: c.flag | c.r).edge, .none)
            XCTAssertTrue(right.edges.isDown)
            // Right released while left is held again.
            _ = right.flagsChanged(keyCode: c.left, flags: c.flag | c.l | c.r)
            XCTAssertEqual(right.flagsChanged(keyCode: c.right, flags: c.flag | c.l).edge, .up)
        }
    }

    func testModifierWithoutDeviceBitsFallsBackToKeyCode() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        XCTAssertEqual(m.flagsChanged(keyCode: 55, flags: command).edge, .none)
        XCTAssertEqual(m.flagsChanged(keyCode: 54, flags: command).edge, .down)
    }

    func testUnrelatedModifiersSuppressAStandaloneModifier() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        XCTAssertEqual(m.flagsChanged(keyCode: 54, flags: command | 0x10 | shift).edge, .none)
        XCTAssertEqual(m.flagsChanged(keyCode: 56, flags: shift | 0x02).edge, .none)
        // Held, then Shift joins: a chord with it, so the hold ends.
        var held = CustomShortcutMatcher(shortcut: rightCommand)
        _ = held.flagsChanged(keyCode: 54, flags: command | 0x10)
        XCTAssertEqual(held.flagsChanged(keyCode: 56, flags: command | 0x10 | shift | 0x02).edge, .up)
    }

    func testStandaloneModifierNeverSwallowsKeys() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        _ = m.flagsChanged(keyCode: 54, flags: command | 0x10)
        XCTAssertFalse(m.keyDown(keyCode: 8, flags: command | 0x10, isRepeat: false).swallow)
        XCTAssertFalse(m.keyUp(keyCode: 54, flags: 0).swallow)
    }

    func testRepeatedOwnModifierEventIsARepress() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        _ = m.flagsChanged(keyCode: 54, flags: command | 0x10)
        XCTAssertEqual(m.flagsChanged(keyCode: 54, flags: command | 0x10).edge, .repress)
    }

    func testGlobeKey() {
        var m = CustomShortcutMatcher(
            shortcut: CustomShortcut(keyCode: 63, modifiers: 0, isModifier: true))
        XCTAssertEqual(m.flagsChanged(keyCode: 63, flags: fn).edge, .down)
        XCTAssertEqual(m.flagsChanged(keyCode: 63, flags: 0).edge, .up)
        // fn with another modifier is a chord, never a start.
        XCTAssertEqual(m.flagsChanged(keyCode: 63, flags: fn | command).edge, .none)
        // Karabiner's 179 without the fn bit while Globe is still down.
        XCTAssertEqual(m.flagsChanged(keyCode: 179, flags: fn).edge, .down)
        // Read as still held (as the fn preset does), so it never ends the hold.
        XCTAssertNotEqual(
            m.flagsChanged(keyCode: 179, flags: 0, sessionFlags: { self.fn }).edge, .up)
        XCTAssertTrue(m.edges.isDown)
        XCTAssertEqual(m.flagsChanged(keyCode: 179, flags: 0, sessionFlags: { 0 }).edge, .up)
    }

    func testCapsLockFollowsItsLockState() {
        var m = CustomShortcutMatcher(
            shortcut: CustomShortcut(keyCode: 57, modifiers: 0, isModifier: true))
        XCTAssertEqual(m.flagsChanged(keyCode: 57, flags: caps).edge, .down)
        // Its own release event while still locked is not a second press.
        XCTAssertEqual(m.flagsChanged(keyCode: 57, flags: caps).edge, .none)
        // Shift while locked starts and stops nothing.
        XCTAssertEqual(m.flagsChanged(keyCode: 56, flags: caps | shift).edge, .none)
        XCTAssertEqual(m.flagsChanged(keyCode: 57, flags: 0).edge, .up)
        // Caps already on from before (another key's event) does not start one.
        var fresh = CustomShortcutMatcher(
            shortcut: CustomShortcut(keyCode: 57, modifiers: 0, isModifier: true))
        XCTAssertEqual(fresh.flagsChanged(keyCode: 56, flags: caps | shift).edge, .none)
    }

    func testResyncReleasesAModifier() {
        var m = CustomShortcutMatcher(shortcut: rightCommand)
        _ = m.flagsChanged(keyCode: 54, flags: command | 0x10)
        XCTAssertEqual(m.resync(heldFlags: command | 0x10).edge, .none)
        XCTAssertEqual(m.resync(heldFlags: command | 0x08).edge, .up)
        XCTAssertFalse(m.edges.isDown)
    }

    /// The matcher's edges drive the same tap latch as fn and Right Option.
    func testCustomEdgesThroughTheTapLatch() {
        var m = CustomShortcutMatcher(shortcut: f13)
        var latch = HoldKeyTapLatch()
        XCTAssertEqual(m.keyDown(keyCode: 105, flags: 0, isRepeat: false).edge, .down)
        XCTAssertEqual(latch.keyDown(at: 0), .start)
        XCTAssertEqual(m.keyUp(keyCode: 105, flags: 0).edge, .up)
        XCTAssertEqual(latch.keyUp(at: 100_000_000), .none)
        XCTAssertTrue(latch.latched)
        XCTAssertEqual(m.keyDown(keyCode: 105, flags: 0, isRepeat: false).edge, .down)
        XCTAssertEqual(latch.keyDown(at: 2_000_000_000), .stop)
    }

    // MARK: Recorder

    func testRecorderEscCancels() {
        var r = ShortcutRecorder()
        XCTAssertEqual(r.keyDown(keyCode: 53, flags: 0), .cancel)
        // ⌘Esc is a chord, so it binds.
        XCTAssertEqual(
            r.keyDown(keyCode: 53, flags: command),
            .capture(CustomShortcut(keyCode: 53, modifiers: command, isModifier: false)))
    }

    func testRecorderCapturesAKeyAndAChord() {
        var r = ShortcutRecorder()
        XCTAssertEqual(r.keyDown(keyCode: 105, flags: fn), .capture(f13))
        var chord = ShortcutRecorder()
        XCTAssertEqual(chord.flagsChanged(keyCode: 59, flags: control | 0x01), .pending)
        XCTAssertEqual(chord.keyDown(keyCode: 49, flags: control | 0x01), .capture(ctrlSpace))
    }

    func testRecorderCapturesALoneModifierOnRelease() {
        var r = ShortcutRecorder()
        XCTAssertEqual(r.flagsChanged(keyCode: 54, flags: command | 0x10), .pending)
        XCTAssertEqual(r.flagsChanged(keyCode: 54, flags: 0), .capture(rightCommand))
        var left = ShortcutRecorder()
        _ = left.flagsChanged(keyCode: 58, flags: option | 0x20)
        XCTAssertEqual(
            left.flagsChanged(keyCode: 58, flags: 0),
            .capture(CustomShortcut(keyCode: 58, modifiers: 0, isModifier: true)))
    }

    func testRecorderIgnoresTwoModifiersReleasedWithoutAKey() {
        var r = ShortcutRecorder()
        _ = r.flagsChanged(keyCode: 54, flags: command | 0x10)
        _ = r.flagsChanged(keyCode: 56, flags: command | 0x10 | shift | 0x02)
        XCTAssertEqual(r.flagsChanged(keyCode: 56, flags: command | 0x10), .pending)
        XCTAssertEqual(r.flagsChanged(keyCode: 54, flags: 0), .pending)
        // The next lone press binds as usual.
        _ = r.flagsChanged(keyCode: 60, flags: shift | 0x04)
        XCTAssertEqual(
            r.flagsChanged(keyCode: 60, flags: 0),
            .capture(CustomShortcut(keyCode: 60, modifiers: 0, isModifier: true)))
    }

    func testRecorderCapsLockAndGlobe() {
        var r = ShortcutRecorder()
        XCTAssertEqual(
            r.flagsChanged(keyCode: 57, flags: caps),
            .capture(CustomShortcut(keyCode: 57, modifiers: 0, isModifier: true)))
        var g = ShortcutRecorder()
        XCTAssertEqual(g.flagsChanged(keyCode: 63, flags: fn), .pending)
        XCTAssertEqual(g.keyDown(keyCode: 179, flags: fn), .pending)
        XCTAssertEqual(
            g.flagsChanged(keyCode: 63, flags: 0),
            .capture(CustomShortcut(keyCode: 63, modifiers: 0, isModifier: true)))
    }
}
