import XCTest

@testable import PhononBar

@MainActor
final class AutoLearnEditTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "phonon-autolearn-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    func testAutoLearnAddsHighConfidenceTermsWithObservedSourceAndUndoRevertsCleanly() throws {
        let store = NativeAppStore(supportDirectory: directory)
        store.addDictionaryEntry(phrase: "ExistingTerm", replacement: nil)

        let candidates = [
            AutoLearnCandidate(
                phrase: "PufferLib", observedSource: "buffer lip", screenConfirmed: false),
            AutoLearnCandidate(
                phrase: "Mario Kart Wii", observedSource: "mario cart we", screenConfirmed: true),
            AutoLearnCandidate(
                phrase: "quick", observedSource: "fast", screenConfirmed: false),  // ordinary English swap
            AutoLearnCandidate(
                phrase: "the", observedSource: "a", screenConfirmed: false),  // stopword
        ]

        let batch = store.applyAutoLearned(candidates: candidates, nowUnixMs: 1_796_200_000_000)
        XCTAssertEqual(batch.addedPhrases, ["PufferLib", "Mario Kart Wii"])

        let puffer = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "PufferLib" })
        XCTAssertTrue(puffer.spokenForms.contains("buffer lip"))
        XCTAssertEqual(puffer.source, "auto-learn:user-edit")

        let mk = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "Mario Kart Wii" })
        XCTAssertTrue(mk.spokenForms.contains("mario cart we"))

        // Low-confidence ordinary words must NOT be added.
        XCTAssertNil(store.dictionaryEntries.first { $0.phrase == "quick" })
        XCTAssertNil(store.dictionaryEntries.first { $0.phrase == "the" })

        // Undo removes auto-added entries cleanly without touching pre-existing entries.
        store.undoAutoLearned(batch)
        XCTAssertNil(store.dictionaryEntries.first { $0.phrase == "PufferLib" })
        XCTAssertNil(store.dictionaryEntries.first { $0.phrase == "Mario Kart Wii" })
        XCTAssertNotNil(store.dictionaryEntries.first { $0.phrase == "ExistingTerm" })
    }

    func testAutoLearnCapsAtFourPerDictationAndPrioritizesCapitalizedOrScreenConfirmed() {
        let store = NativeAppStore(supportDirectory: directory)
        let candidates = [
            AutoLearnCandidate(phrase: "nvfp4", observedSource: "env fp4", screenConfirmed: false),
            AutoLearnCandidate(phrase: "ZorblaxOne", observedSource: "zor blacks one", screenConfirmed: false),
            AutoLearnCandidate(phrase: "QdrantTwo", observedSource: "quadrant two", screenConfirmed: false),
            AutoLearnCandidate(phrase: "KernelsThree", observedSource: "colonels three", screenConfirmed: false),
            AutoLearnCandidate(phrase: "BlackwellFour", observedSource: "black well four", screenConfirmed: false),
            AutoLearnCandidate(phrase: "TritonFive", observedSource: "try ton five", screenConfirmed: true),
        ]

        let batch = store.applyAutoLearned(candidates: candidates, nowUnixMs: 1_796_200_000_000)
        XCTAssertEqual(batch.addedPhrases.count, 4)
        XCTAssertTrue(batch.addedPhrases.contains("TritonFive"), "screen-confirmed term must be prioritized")
    }

    func testAutoLearnAugmentingExistingEntryRestoresPriorSpokenFormsOnUndo() throws {
        let store = NativeAppStore(supportDirectory: directory)
        store.addDictionaryEntry(phrase: "Phonon", replacement: nil)

        let batch = store.applyAutoLearned(
            candidates: [
                AutoLearnCandidate(phrase: "Phonon", observedSource: "phone on", screenConfirmed: false)
            ],
            nowUnixMs: 1_796_200_000_000)
        let updated = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "Phonon" })
        XCTAssertTrue(updated.spokenForms.contains("phone on"))

        store.undoAutoLearned(batch)
        let reverted = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "Phonon" })
        XCTAssertFalse(reverted.spokenForms.contains("phone on"))
    }

    func testAutoLearnBlocksCommonEnglishWordSpokenFormPoisoning() throws {
        let store = NativeAppStore(supportDirectory: directory)
        let batch = store.applyAutoLearned(
            candidates: [
                AutoLearnCandidate(phrase: "Phonon", observedSource: "iPhone", screenConfirmed: true),
                AutoLearnCandidate(
                    phrase: "FluidAudio", observedSource: "forward", screenConfirmed: true),
                AutoLearnCandidate(
                    phrase: "Parakeet", observedSource: "pair a keet", screenConfirmed: false),
            ],
            nowUnixMs: 1_796_200_000_000)

        XCTAssertEqual(batch.addedPhrases, ["Phonon", "FluidAudio", "Parakeet"])
        let phonon = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "Phonon" })
        XCTAssertTrue(
            phonon.spokenForms.isEmpty,
            "common word 'iPhone' must NEVER be stored as spokenForm for Phonon")
        let fluid = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "FluidAudio" })
        XCTAssertTrue(
            fluid.spokenForms.isEmpty,
            "common word 'forward' must NEVER be stored as spokenForm for FluidAudio")
        let parakeet = try XCTUnwrap(store.dictionaryEntries.first { $0.phrase == "Parakeet" })
        XCTAssertEqual(parakeet.spokenForms, ["pair a keet"])
    }

    func testEditObservationTrackerRecoversWhenPlaceholderDisappearsOnPaste() throws {
        // Electron/web chat boxes often expose placeholder text before paste that vanishes after paste.
        let result = EditObservationTracker.start(
            pasted: "Check buffer lip throughput.",
            contentsBefore: "Reply to Claude...",
            selectionBefore: NSRange(location: 18, length: 0),
            contentsAfter: "Check buffer lip throughput.",
            now: 100.0)
        var tracker = try result.get()
        XCTAssertNil(tracker.observe(contents: "Check PufferLib throughput.", now: 102.0))
        XCTAssertEqual(
            tracker.observe(contents: "Check PufferLib throughput.", now: 108.0),
            .quietAfterEdit)
        let finished = tracker.finish(reason: .quietAfterEdit, now: 108.0)
        XCTAssertEqual(finished.pasted, "Check buffer lip throughput.")
        XCTAssertEqual(finished.edited, "Check PufferLib throughput.")
    }
}
