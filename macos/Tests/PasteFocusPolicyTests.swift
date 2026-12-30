import AppKit
import XCTest

@testable import PhononBar

/// Phonon never pastes into itself, and a headless switch to accessory yields
/// focus instead of stealing it from whatever the user was using.
final class PasteFocusPolicyTests: XCTestCase {
    // MARK: Self-paste guard (Typer.emit)

    func testPhononFrontmostWithoutTargetRefusesSelfPaste() {
        let ownPID: Int32 = 4242
        XCTAssertTrue(PasteFocusPolicy.refusesSelfPaste(frontmostPID: ownPID, ownPID: ownPID))
        XCTAssertFalse(PasteFocusPolicy.activatesTarget(
            frontmostPID: ownPID, ownPID: ownPID, targetPID: nil, targetTerminated: true))
    }

    func testPhononFrontmostWithTerminatedTargetRefusesSelfPaste() {
        let ownPID: Int32 = 4242
        XCTAssertTrue(PasteFocusPolicy.refusesSelfPaste(frontmostPID: ownPID, ownPID: ownPID))
        XCTAssertFalse(PasteFocusPolicy.activatesTarget(
            frontmostPID: ownPID, ownPID: ownPID, targetPID: 99, targetTerminated: true))
    }

    func testPhononFrontmostWithRealTargetActivatesItInsteadOfRefusing() {
        let ownPID: Int32 = 4242
        XCTAssertTrue(PasteFocusPolicy.activatesTarget(
            frontmostPID: ownPID, ownPID: ownPID, targetPID: 99, targetTerminated: false))
        XCTAssertFalse(PasteFocusPolicy.refusesSelfPaste(frontmostPID: 99, ownPID: ownPID))
    }

    func testTargetRunningInsidePhononIsNeverActivated() {
        let ownPID: Int32 = 4242
        XCTAssertFalse(PasteFocusPolicy.activatesTarget(
            frontmostPID: ownPID, ownPID: ownPID, targetPID: ownPID,
            targetTerminated: false))
    }

    // Negative controls: another app frontmost triggers neither guard.
    func testAnotherAppFrontmostNeitherActivatesNorRefuses() {
        let ownPID: Int32 = 4242
        XCTAssertFalse(PasteFocusPolicy.refusesSelfPaste(frontmostPID: 99, ownPID: ownPID))
        XCTAssertFalse(PasteFocusPolicy.activatesTarget(
            frontmostPID: 99, ownPID: ownPID, targetPID: 99, targetTerminated: false))
        XCTAssertFalse(PasteFocusPolicy.activatesTarget(
            frontmostPID: nil, ownPID: ownPID, targetPID: nil, targetTerminated: true))
    }

    // Negative control: an accepted activation of a real external target must
    // not trip the self-paste guard even if frontmostApplication is still
    // stale (AppKit updates it asynchronously after the 50 ms spin).
    func testAcceptedExternalActivationOverridesStaleSelfFrontmost() {
        let ownPID: Int32 = 4242
        XCTAssertFalse(PasteFocusPolicy.refusesSelfPaste(
            frontmostPID: ownPID, ownPID: ownPID, activationAccepted: true))
    }

    // Failed activation requests do not override the self-paste guard.
    func testFailedActivationKeepsSelfPasteRefusal() {
        let ownPID: Int32 = 4242
        XCTAssertTrue(PasteFocusPolicy.refusesSelfPaste(
            frontmostPID: ownPID, ownPID: ownPID, activationAccepted: false))
    }

    // MARK: Insertion failure surfacing (notPasted card)

    func testRefusedSelfPasteErrorSurfacesDictatedText() {
        let error = NSError(domain: "PhononBar", code: 5)
        XCTAssertTrue(PasteFocusPolicy.surfacesNotPasted(
            error: error, accessibilityTrusted: true))
    }

    func testAccessibilityErrorSurfacesDictatedText() {
        let error = NSError(domain: "PhononBar", code: 1)
        XCTAssertTrue(PasteFocusPolicy.surfacesNotPasted(
            error: error, accessibilityTrusted: false))
    }

    func testOtherErrorsDoNotSurfaceNotPastedCard() {
        XCTAssertFalse(PasteFocusPolicy.surfacesNotPasted(
            error: NSError(domain: "PhononBar", code: 2), accessibilityTrusted: true))
        XCTAssertFalse(PasteFocusPolicy.surfacesNotPasted(
            error: NSError(domain: "Other", code: 5), accessibilityTrusted: true))
    }

    // MARK: Accessory policy switch (applyDockVisibility)

    func testHeadlessAccessorySwitchDeactivatesToYieldFocus() {
        XCTAssertTrue(PasteFocusPolicy.deactivatesOnAccessorySwitch(
            policy: .accessory, windowWasVisible: false, isActive: true))
    }

    func testVisibleWindowAccessorySwitchKeepsReactivationPathInstead() {
        XCTAssertFalse(PasteFocusPolicy.deactivatesOnAccessorySwitch(
            policy: .accessory, windowWasVisible: true, isActive: true))
    }

    func testRegularPolicySwitchNeverDeactivates() {
        XCTAssertFalse(PasteFocusPolicy.deactivatesOnAccessorySwitch(
            policy: .regular, windowWasVisible: false, isActive: true))
    }

    func testAlreadyInactiveAccessorySwitchNeverDeactivates() {
        XCTAssertFalse(PasteFocusPolicy.deactivatesOnAccessorySwitch(
            policy: .accessory, windowWasVisible: false, isActive: false))
    }
}
