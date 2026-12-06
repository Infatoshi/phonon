import XCTest

@testable import PhononBar

@MainActor
final class TextboxContextAndJoinTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "phonon-tb-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    func testFreshInstallEnablesTextboxContextByDefaultAndSchema4MigrationRespectsOptOut() throws {
        let fresh = NativeAppStore(supportDirectory: directory)
        XCTAssertTrue(fresh.settings.textboxContext, "textbox context should be on by default")
        XCTAssertGreaterThanOrEqual(fresh.settings.schemaVersion, 4)

        // Schema 3 file had old off-by-default false -> migrates to true once.
        let v3Dir = directory.appendingPathComponent("v3", isDirectory: true)
        try FileManager.default.createDirectory(at: v3Dir, withIntermediateDirectories: true)
        try Data(#"{"schema_version":3,"textbox_context":false}"#.utf8).write(
            to: v3Dir.appendingPathComponent("settings.json"))
        let migrated = NativeAppStore(supportDirectory: v3Dir)
        XCTAssertTrue(migrated.settings.textboxContext)

        // Schema 4+ explicit false is preserved as user's choice.
        let v4Dir = directory.appendingPathComponent("v4", isDirectory: true)
        try FileManager.default.createDirectory(at: v4Dir, withIntermediateDirectories: true)
        try Data(#"{"schema_version":4,"textbox_context":false}"#.utf8).write(
            to: v4Dir.appendingPathComponent("settings.json"))
        let optedOut = NativeAppStore(supportDirectory: v4Dir)
        XCTAssertFalse(optedOut.settings.textboxContext)
    }

    func testPlaceholderRejectionAndAppleNotesCaretAffinity() {
        // Known UI placeholders must be dropped rather than treated as user prose.
        for placeholder in [
            "Reply to Claude...",
            "  Tip: Hit ⌘J for AI  ",
            "Tip: Hit Ctrl+J for AI",
        ] {
            let tb = TextboxContext(before: placeholder, selected: "", after: "")
            XCTAssertNil(
                tb.sanitized(bundleID: "com.anthropic.claudefordesktop"),
                "placeholder '\(placeholder)' must be rejected")
        }

        // Notion short placeholder ending with "..." and empty selection/after is rejected.
        let notionPlaceholder = TextboxContext(before: "Write something...", selected: "", after: "")
        XCTAssertNil(notionPlaceholder.sanitized(bundleID: "notion.id"))

        // Real prose ending in "..." with >2 words in Notion is kept.
        let notionReal = TextboxContext(
            before: "We talked about the roadmap...", selected: "", after: "")
        XCTAssertNotNil(notionReal.sanitized(bundleID: "notion.id"))

        // Apple Notes caret-affinity fix: trailing newline on before shifts to after when after is non-empty.
        let notes = TextboxContext(before: "Heading\n", selected: "", after: "Next paragraph")
        let fixed = notes.sanitized(bundleID: "com.apple.Notes")
        XCTAssertEqual(fixed?.before, "Heading")
        XCTAssertEqual(fixed?.after, "\nNext paragraph")
    }

    func testPasteBoundaryJoinHandlesMidSentenceBeforeAfterSelectionProperNounsAndCJK() {
        // Mid-sentence continuation between two halves of a sentence.
        let mid = PasteBoundaryJoin.join(
            text: "The fast kernel.",
            textbox: TextboxContext(before: "We should benchmark", selected: "", after: "before shipping"),
            knownProperNouns: ["CUDA", "Phonon"])
        XCTAssertEqual(mid, " the fast kernel ")

        // Preserves proper nouns / acronyms / pronoun I mid-sentence.
        let proper = PasteBoundaryJoin.join(
            text: "Phonon works well.",
            textbox: TextboxContext(before: "Because", selected: "", after: "on macOS"),
            knownProperNouns: ["Phonon"])
        XCTAssertEqual(proper, " Phonon works well ")

        let pronoun = PasteBoundaryJoin.join(
            text: "I'm ready.",
            textbox: TextboxContext(before: "Since", selected: "", after: ""),
            knownProperNouns: [])
        XCTAssertEqual(pronoun, " I'm ready.")

        // Never doubles existing spaces.
        let alreadySpaced = PasteBoundaryJoin.join(
            text: "Ship it.",
            textbox: TextboxContext(before: "Okay, ", selected: "", after: " now"),
            knownProperNouns: [])
        XCTAssertEqual(alreadySpaced, "ship it")

        // Replacing a lowercase selected word in the middle of a sentence keeps lowercase & no trailing period.
        let replaceSel = PasteBoundaryJoin.join(
            text: "Quantum.",
            textbox: TextboxContext(before: "Use the ", selected: "legacy", after: " engine."),
            knownProperNouns: [])
        XCTAssertEqual(replaceSel, "quantum")

        // CJK surrounding text does not get bogus ASCII spaces injected.
        let cjk = PasteBoundaryJoin.join(
            text: "测试结果",
            textbox: TextboxContext(before: "请检查", selected: "", after: "是否正确"),
            knownProperNouns: [])
        XCTAssertEqual(cjk, "测试结果")
    }
}
