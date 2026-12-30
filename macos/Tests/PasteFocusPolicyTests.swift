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
