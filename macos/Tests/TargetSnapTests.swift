import CoreGraphics
import XCTest

@testable import PhononBar

final class TargetSnapTests: XCTestCase {
    private func makeRemembered(
        pid: pid_t = 42,
        bundleID: String = "dev.lapis.desktop",
        windowID: UInt32? = 100,
        windowTitle: String? = "Workspace",
        urlHost: String? = nil,
        kind: SnapControlKind = .textInput,
        rectAX: CGRect = CGRect(x: 120, y: 640, width: 520, height: 84),
        capturedAt: TimeInterval = 1_000
    ) -> RememberedTarget {
        RememberedTarget(
            id: "snap-1",
            pid: pid,
            bundleID: bundleID,
            appName: "Lapis",
            windowID: windowID,
            windowTitle: windowTitle,
            urlHost: urlHost,
            kind: kind,
            rectAX: rectAX,
            selectedRange: NSRange(location: 4, length: 0),
            capturedAt: capturedAt
        )
    }

    func testClickingBrowserAfterTextboxSnapsToRememberedTextbox() {
        let textbox = makeRemembered(
            pid: 42,
            bundleID: "dev.lapis.desktop",
            windowID: 100,
            rectAX: CGRect(x: 80, y: 700, width: 460, height: 64),
            capturedAt: 100.0
        )
        let browserClick = FocusObservation(
            pid: 99,
            bundleID: "com.google.Chrome",
            appName: "Google Chrome",
            windowID: 205,
            windowTitle: "Documentation - Chrome",
            urlHost: "docs.example.com",
            isBrowser: true,
            isDenied: false,
            isOwnProcess: false,
            controlKind: .nonEditableBrowser,
            rectAX: CGRect(x: 700, y: 80, width: 800, height: 900),
            observedAt: 112.0
        )

        let decision = TargetSnapPolicy.evaluate(
            current: browserClick,
            remembered: textbox,
            rememberedStillAlive: true,
            sameBrowserTabStillActive: true
        )
        XCTAssertEqual(decision, .snapTo(textbox))
    }

    func testClickingNewEditableSearchBoxInBrowserUpdatesInsteadOfOverriding() {
        let oldTextbox = makeRemembered(pid: 42, bundleID: "com.apple.Notes", capturedAt: 100.0)
        let browserSearchBox = FocusObservation(
            pid: 99,
            bundleID: "com.google.Chrome",
            appName: "Google Chrome",
            windowID: 205,
            windowTitle: "Google - Chrome",
            urlHost: "google.com",
            isBrowser: true,
            isDenied: false,
            isOwnProcess: false,
            controlKind: .textInput,
            rectAX: CGRect(x: 720, y: 310, width: 480, height: 44),
            observedAt: 108.0
        )

        let decision = TargetSnapPolicy.evaluate(
            current: browserSearchBox,
            remembered: oldTextbox,
            rememberedStillAlive: true,
            targetIdIfRemembered: "new-search"
        )
        guard case let .rememberCurrent(updated) = decision else {
            return XCTFail("Expected .rememberCurrent for editable browser input, got \(decision)")
        }
        XCTAssertEqual(updated.bundleID, "com.google.Chrome")
        XCTAssertEqual(updated.rectAX, CGRect(x: 720, y: 310, width: 480, height: 44))
    }

    func testSameBrowserTabSwitchPreventsSnappingToDetachedBackgroundTabInput() {
        let tab1Input = makeRemembered(
            pid: 99,
            bundleID: "com.google.Chrome",
            windowID: 205,
            windowTitle: "Claude",
            urlHost: "claude.ai",
            capturedAt: 200.0
        )
        let tab2Body = FocusObservation(
            pid: 99,
            bundleID: "com.google.Chrome",
            appName: "Google Chrome",
            windowID: 205,
            windowTitle: "Home / X",
            urlHost: "x.com",
            isBrowser: true,
            isDenied: false,
            isOwnProcess: false,
            controlKind: .nonEditableBrowser,
            rectAX: CGRect(x: 0, y: 80, width: 1200, height: 800),
            observedAt: 215.0
        )

        let sameTab = TargetSnapPolicy.sameTab(remembered: tab1Input, current: tab2Body)
        XCTAssertFalse(sameTab)
        let decision = TargetSnapPolicy.evaluate(
            current: tab2Body,
            remembered: tab1Input,
            rememberedStillAlive: true,
            sameBrowserTabStillActive: sameTab
        )
        XCTAssertEqual(decision, .keepArmedNoOverlay)
    }

    func testSameBrowserPageClickOutsideTextboxSnapsBackToTextbox() {
        let samePageInput = makeRemembered(
            pid: 99,
            bundleID: "com.google.Chrome",
            windowID: 205,
            windowTitle: "Claude",
            urlHost: "claude.ai",
            capturedAt: 200.0
        )
        let samePageBody = FocusObservation(
            pid: 99,
            bundleID: "com.google.Chrome",
            appName: "Google Chrome",
            windowID: 205,
            windowTitle: "Claude",
            urlHost: "claude.ai",
            isBrowser: true,
            isDenied: false,
            isOwnProcess: false,
            controlKind: .nonEditableBrowser,
            rectAX: CGRect(x: 0, y: 80, width: 1200, height: 800),
            observedAt: 204.0
        )

        let sameTab = TargetSnapPolicy.sameTab(remembered: samePageInput, current: samePageBody)
        XCTAssertTrue(sameTab)
        XCTAssertEqual(
            TargetSnapPolicy.evaluate(
                current: samePageBody,
                remembered: samePageInput,
                rememberedStillAlive: true,
                sameBrowserTabStillActive: sameTab
            ),
            .snapTo(samePageInput)
        )
    }

    func testSecureFieldClearsRememberedTargetAndStaleOrClosedTargetNeverSnaps() {
        let textbox = makeRemembered(capturedAt: 100.0)
        let passwordField = FocusObservation(
            pid: 77,
            bundleID: "com.1password.1password",
            appName: "1Password",
            windowID: 88,
            windowTitle: "Unlock",
            urlHost: nil,
            isBrowser: false,
            isDenied: true,
            isOwnProcess: false,
            controlKind: .secure,
            rectAX: CGRect(x: 300, y: 300, width: 250, height: 32),
            observedAt: 105.0
        )
        XCTAssertEqual(
            TargetSnapPolicy.evaluate(
                current: passwordField,
                remembered: textbox,
                rememberedStillAlive: true
            ),
            .clear
        )

        let browser = FocusObservation(
            pid: 99,
            bundleID: "com.apple.Safari",
            appName: "Safari",
            windowID: 55,
            windowTitle: "Docs",
            urlHost: "apple.com",
            isBrowser: true,
            isDenied: false,
            isOwnProcess: false,
            controlKind: .nonEditableBrowser,
            rectAX: nil,
            observedAt: 100.0 + TargetSnapPolicy.maxAgeSeconds + 5
        )
        XCTAssertEqual(
            TargetSnapPolicy.evaluate(
                current: browser,
                remembered: textbox,
                rememberedStillAlive: true
            ),
            .keepArmedNoOverlay
        )
        XCTAssertEqual(
            TargetSnapPolicy.evaluate(
                current: browser,
                remembered: makeRemembered(capturedAt: 100.0 + TargetSnapPolicy.maxAgeSeconds),
                rememberedStillAlive: false
            ),
            .keepArmedNoOverlay
        )
    }

    func testAxToCocoaConversionAndMultiMonitorOverlayClamping() {
        // Main display height = 1080. AX rect (x: 100, y: 200, w: 400, h: 60) ->
        // Cocoa y = 1080 - (200 + 60) = 820.
        let cocoaMain = SnapRectConverter.cocoaRect(
            fromAXRect: CGRect(x: 100, y: 200, width: 400, height: 60),
            primaryScreenHeight: 1080
        )
        XCTAssertEqual(cocoaMain, CGRect(x: 100, y: 820, width: 400, height: 60))

        // Secondary display directly above main display (AX y = -1440..0 -> top edge y = -1440, h = 40).
        // Cocoa y = 1080 - (-1440 + 40) = 2480.
        let cocoaAbove = SnapRectConverter.cocoaRect(
            fromAXRect: CGRect(x: 50, y: -1440, width: 300, height: 40),
            primaryScreenHeight: 1080
        )
        XCTAssertEqual(cocoaAbove, CGRect(x: 50, y: 2480, width: 300, height: 40))

        // Overlay panel near top-left edge clamps cleanly inside screenBounds.
        let screen = CGRect(x: 0, y: 0, width: 1920, height: 1080)
        let edgeTarget = CGRect(x: 2, y: 1030, width: 300, height: 48)
        let panel = SnapRectConverter.overlayPanelFrame(forCocoaTarget: edgeTarget, screenBounds: screen)
        XCTAssertGreaterThanOrEqual(panel.minX, screen.minX)
        XCTAssertLessThanOrEqual(panel.maxY, screen.maxY)
    }

    func testSnapRingPerimeterWrapAroundIsContinuousAndBounded() {
        let rect = CGRect(x: 10, y: 20, width: 400, height: 80)
        let p0 = SnapRingGeometry.pointOnRoundedRect(rect, cornerRadius: 10, fraction: 0.0)
        let p1 = SnapRingGeometry.pointOnRoundedRect(rect, cornerRadius: 10, fraction: 1.0)
        let pNeg = SnapRingGeometry.pointOnRoundedRect(rect, cornerRadius: 10, fraction: -0.25)
        let pPos = SnapRingGeometry.pointOnRoundedRect(rect, cornerRadius: 10, fraction: 0.75)
        XCTAssertEqual(p0.x, p1.x, accuracy: 0.01)
        XCTAssertEqual(p0.y, p1.y, accuracy: 0.01)
        XCTAssertEqual(pNeg.x, pPos.x, accuracy: 0.01)
        XCTAssertEqual(pNeg.y, pPos.y, accuracy: 0.01)

        let beads = SnapRingGeometry.beadFrame(in: rect, cornerRadius: 10, phase: 0.02)
        XCTAssertEqual(beads.beadPoints.count, 3)
        XCTAssertEqual(beads.trailPoints.count, 18)
        for pt in [beads.headPoint] + beads.beadPoints + beads.trailPoints {
            XCTAssertGreaterThanOrEqual(pt.x, rect.minX - 0.5)
            XCTAssertLessThanOrEqual(pt.x, rect.maxX + 0.5)
            XCTAssertGreaterThanOrEqual(pt.y, rect.minY - 0.5)
            XCTAssertLessThanOrEqual(pt.y, rect.maxY + 0.5)
        }
    }
}
