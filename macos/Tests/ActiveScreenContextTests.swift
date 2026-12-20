import XCTest

@testable import PhononBar

final class ActiveScreenContextTests: XCTestCase {
    func testPromptTextPrioritizesBottomActiveRegionWhenCaptureExceedsBudget() {
        var collection = ScreenContextCollection()
        // Simulate a terminal/chat window with 400 words of stale top scrollback/chrome
        // followed by 60 words of active recent conversation at the bottom.
        let staleLines = (1...80).map { i in
            "staleheader\(i) tabbar\(i) sidebar\(i) oldlog\(i) archive\(i)"
        }
        let activeLines = [
            "Agent reply: The PufferLib vector environment runs the harness loop on gpu-node-1 GPU 1.",
            "Please verify whether the deterministic tape replays Mario Kart Wii cleanly across laps.",
            "Next milestone is checking DAgger rollouts against the go_explore_bank checkpoint.",
        ]
        let fullText = (staleLines + activeLines).joined(separator: "\n")
        collection.add(keys: ["10|1|lapis"], text: fullText, isFocused: true)

        let prompt = collection.activePromptText(maxWords: 350)
        let words = prompt.split(whereSeparator: \.isWhitespace)
        XCTAssertLessThanOrEqual(words.count, 350)
        XCTAssertTrue(prompt.contains("PufferLib"), "bottom active reply must survive 350-word cap")
        XCTAssertTrue(prompt.contains("harness"), "lowercase active domain terms must survive 350-word cap")
        XCTAssertTrue(prompt.contains("go_explore_bank"), "last line near cursor must survive")
        XCTAssertFalse(words.contains("staleheader1"), "topmost stale chrome should be dropped first")
    }

    func testPromptTextPlacesFocusedWindowAheadOfBackgroundWindow() {
        var collection = ScreenContextCollection()
        let bgWords = (1...260).map { "backgroundtoken\($0)" }.joined(separator: " ")
        collection.add(keys: ["20|2|Chrome"], text: bgWords, isFocused: false)
        collection.add(
            keys: ["10|1|Lapis"],
            text: "Active chat: compare Ergo throughput on Bedrock harness before KernelBench.",
            isFocused: true)

        let prompt = collection.activePromptText(maxWords: 350)
        let focusedRange = prompt.range(of: "Ergo throughput")
        let bgRange = prompt.range(of: "backgroundtoken260")
        XCTAssertNotNil(focusedRange, "focused window text must be included")
        if let focusedRange, let bgRange {
            XCTAssertLessThan(
                focusedRange.lowerBound, bgRange.lowerBound,
                "focused window must precede background windows inside the 350-word prefix")
        }
    }

    func testShortCapturePreservesExactContentWithoutReordering() {
        var collection = ScreenContextCollection()
        collection.add(keys: ["10|1|Notes"], text: "Line one\nLine two\nLine three", isFocused: true)
        XCTAssertEqual(collection.activePromptText(maxWords: 350), "Line one\nLine two\nLine three")
    }

    func testScreenVocabularyLRURemembersPerAppEvictsOldestAndRespectsDenylist() {
        var lru = ScreenVocabularyLRU(maxTermsPerApp: 50)
        let denylist = ContextPolicy.defaultDenylist

        // Record 55 distinct terms for Lapis; oldest 5 must be evicted, newest kept first.
        let batch1 = (1...30).map { "TermAlpha\($0)" }
        let batch2 = (31...55).map { "TermAlpha\($0)" }
        lru.record(terms: batch1, bundleID: "dev.lapis.desktop", host: nil, denylist: denylist)
        lru.record(terms: batch2, bundleID: "dev.lapis.desktop", host: nil, denylist: denylist)

        let lapisTerms = lru.terms(for: "dev.lapis.desktop", host: nil, denylist: denylist)
        XCTAssertEqual(lapisTerms.count, 50)
        XCTAssertTrue(lapisTerms.contains("TermAlpha55"))
        XCTAssertFalse(lapisTerms.contains("TermAlpha1"), "oldest terms beyond 50 must evict")

        // App isolation: Slack must not see Lapis terms.
        lru.record(terms: ["SlackOnlyTerm"], bundleID: "com.tinyspeck.slackmacgap", host: nil, denylist: denylist)
        XCTAssertEqual(
            lru.terms(for: "com.tinyspeck.slackmacgap", host: nil, denylist: denylist),
            ["SlackOnlyTerm"])
        XCTAssertFalse(lapisTerms.contains("SlackOnlyTerm"))

        // Private app / site must NEVER be cached or returned.
        lru.record(terms: ["SecretDiscordTerm"], bundleID: "com.hnc.Discord", host: nil, denylist: denylist)
        XCTAssertEqual(lru.terms(for: "com.hnc.Discord", host: nil, denylist: denylist), [])
        lru.record(
            terms: ["SecretWebDiscord"], bundleID: "com.google.Chrome", host: "discord.com",
            denylist: denylist)
        XCTAssertEqual(
            lru.terms(for: "com.google.Chrome", host: "discord.com", denylist: denylist), [])

        // Merge helper puts fresh terms ahead of cached terms without case-insensitive duplicates.
        let merged = lru.mergedTerms(
            fresh: ["TermAlpha55", "BrandNewEntity"],
            bundleID: "dev.lapis.desktop", host: nil, denylist: denylist, limit: 24)
        XCTAssertEqual(merged.first, "TermAlpha55")
        XCTAssertEqual(merged.dropFirst().first, "BrandNewEntity")
        XCTAssertEqual(merged.filter { $0.caseInsensitiveCompare("TermAlpha55") == .orderedSame }.count, 1)
    }

    func testPromptTextIncludesWindowTitleAndFallsBackToAXTextWhenOCREmpty() {
        var collection = ScreenContextCollection()
        collection.setAXFallback(
            text: "Editing pe.mm and ScreenVocabulary.swift for cmux context capture.",
            title: "phonon — cmux")
        let axPrompt = collection.activePromptText(maxWords: 350)
        XCTAssertTrue(axPrompt.hasPrefix("[Window: phonon — cmux]\n"), axPrompt)
        XCTAssertTrue(axPrompt.contains("ScreenVocabulary.swift"), axPrompt)

        // Once real OCR arrives, OCR takes priority over AX fallback while preserving title.
        collection.add(
            keys: ["10|1|cmux"],
            text: "OCR visible line: LFM3-1.7B with DFlash2 drafter",
            isFocused: true)
        let ocrPrompt = collection.activePromptText(maxWords: 350)
        XCTAssertTrue(ocrPrompt.hasPrefix("[Window: phonon — cmux]\n"), ocrPrompt)
        XCTAssertTrue(ocrPrompt.contains("DFlash2"), ocrPrompt)
        XCTAssertFalse(ocrPrompt.contains("ScreenVocabulary.swift"), ocrPrompt)
    }
}
