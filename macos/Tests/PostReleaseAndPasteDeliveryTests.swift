import XCTest

@testable import PhononBar

final class PostReleaseAndPasteDeliveryTests: XCTestCase {
    func testPostReleaseTailStopsEarlyOnTwoConsecutiveQuietBlocks() {
        var tail = PostReleaseTailState(
            quietThresholdDb: -45.0,
            requiredQuietBlocks: 2,
            maxDurationMs: 180,
            blockDurationMs: 40)
        tail.begin()

        // First quiet block (40 ms): keep listening.
        XCTAssertEqual(tail.feedBlock(rmsDb: -52.0), .continueListening)
        // Second consecutive quiet block (80 ms): stop early!
        XCTAssertEqual(tail.feedBlock(rmsDb: -55.0), .stop(reason: .quiet))
        XCTAssertEqual(tail.elapsedMs, 80)
    }

    func testPostReleaseTailExtendsDuringActiveSpeechAndStopsAtHardCap() {
        var tail = PostReleaseTailState(
            quietThresholdDb: -45.0,
            requiredQuietBlocks: 2,
            maxDurationMs: 180,
            blockDurationMs: 40)
        tail.begin()

        // Speech energy continues after key-up, then one brief dip, then speech again.
        XCTAssertEqual(tail.feedBlock(rmsDb: -22.0), .continueListening)
        XCTAssertEqual(tail.feedBlock(rmsDb: -50.0), .continueListening)  // 1 quiet block
        XCTAssertEqual(tail.feedBlock(rmsDb: -25.0), .continueListening)  // resets quiet streak
        XCTAssertEqual(tail.feedBlock(rmsDb: -28.0), .continueListening)  // 160 ms
        // 5th block reaches 200 ms >= 180 ms hard cap.
        XCTAssertEqual(tail.feedBlock(rmsDb: -26.0), .stop(reason: .capReached))

        // Reset allows reuse on next pass cleanly.
        tail.reset()
        XCTAssertFalse(tail.isActive)
        XCTAssertEqual(tail.elapsedMs, 0)
    }

    func testCodingCLIChunkingSplitsLongPastesLosslesslyAndDetectsTargets() {
        XCTAssertEqual(
            PasteDeliveryPolicy.codingCLI(bundleID: "com.mitchellh.ghostty", windowTitle: "claude - phonon"),
            .claude)
        XCTAssertEqual(
            PasteDeliveryPolicy.codingCLI(bundleID: "com.googlecode.iterm2", windowTitle: "codex --model gpt"),
            .codex)
        XCTAssertNil(
            PasteDeliveryPolicy.codingCLI(bundleID: "com.apple.Notes", windowTitle: "claude notes"))

        // Long multi-paragraph prompt for Claude (>600 chars, >=3 newlines).
        let longPrompt = (1...8).map { i in
            "Paragraph \(i): Verify kernel benchmark latency across batch sizes 1, 8, and 32 with full memory audit and zero regressions before merging."
        }.joined(separator: "\n")
        let chunks = PasteDeliveryPolicy.chunks(for: longPrompt, cli: .claude)
        XCTAssertGreaterThan(chunks.count, 1)
        for chunk in chunks {
            XCTAssertLessThanOrEqual(chunk.count, 600)
        }
        XCTAssertEqual(chunks.joined(), longPrompt, "chunking must be 100% lossless")

        // Short prompt stays single chunk.
        let shortPrompt = "Run cargo test now."
        XCTAssertEqual(PasteDeliveryPolicy.chunks(for: shortPrompt, cli: .claude), [shortPrompt])

        // `cmux` gets safe coding-CLI chunking even when workspace window title omits "claude".
        XCTAssertEqual(
            PasteDeliveryPolicy.codingCLI(bundleID: "com.cmuxterm.app", windowTitle: "phonon"),
            .claude)
        XCTAssertEqual(
            PasteDeliveryPolicy.codingCLI(bundleID: "com.cmuxterm.app", windowTitle: "codex - phonon"),
            .codex)
    }

    func testPostReleaseTailAdaptiveWhisperThresholdScalesWithSpeechLevel() {
        // Loud speech (-22 dB) clamps at -42 dB.
        XCTAssertEqual(PostReleaseTailState.adaptiveQuietThresholdDb(speechLevelDb: -22.0), -42.0)
        // Quiet speech (-36 dB) lowers threshold to -50 dB.
        XCTAssertEqual(PostReleaseTailState.adaptiveQuietThresholdDb(speechLevelDb: -36.0), -50.0)
        // Whispered speech (-48 dB) floors at -58 dB so -52 dB trailing whisper is NOT clipped.
        XCTAssertEqual(PostReleaseTailState.adaptiveQuietThresholdDb(speechLevelDb: -48.0), -58.0)

        var tail = PostReleaseTailState(requiredQuietBlocks: 2, maxDurationMs: 180, blockDurationMs: 40)
        tail.begin(speechLevelDb: -48.0)
        XCTAssertEqual(tail.feedBlock(rmsDb: -52.0), .continueListening)
        XCTAssertEqual(tail.feedBlock(rmsDb: -53.0), .continueListening)
        XCTAssertEqual(tail.feedBlock(rmsDb: -60.0), .continueListening)
        XCTAssertEqual(tail.feedBlock(rmsDb: -61.0), .stop(reason: .quiet))
    }

    func testChromePasteDropProtectionAndBoundaryNBSP() {
        XCTAssertTrue(PasteDeliveryPolicy.usesChromePasteWorkaround(bundleID: "com.google.Chrome"))
        XCTAssertTrue(PasteDeliveryPolicy.usesChromePasteWorkaround(bundleID: "com.brave.Browser"))
        XCTAssertFalse(PasteDeliveryPolicy.usesChromePasteWorkaround(bundleID: "com.apple.Notes"))

        let nbsp = "\u{00A0}"
        let protectedTrailing = PasteDeliveryPolicy.protectBoundarySpaces(
            "hello world ", before: "", after: "next")
        XCTAssertEqual(protectedTrailing, "hello world" + nbsp)

        let unprotectedEnd = PasteDeliveryPolicy.protectBoundarySpaces(
            "hello world ", before: "", after: "")
        XCTAssertEqual(unprotectedEnd, "hello world ")
    }

    func testCodexChunkingCapsAtOneThousandCharactersWithoutLoss() {
        // Exactly the cap stays whole.
        let exact = String(repeating: "a", count: 1000)
        XCTAssertEqual(PasteDeliveryPolicy.chunks(for: exact, cli: .codex), [exact])

        // One character over splits, and joining restores the original text.
        let over = String(repeating: "b", count: 1001)
        let chunks = PasteDeliveryPolicy.chunks(for: over, cli: .codex)
        XCTAssertEqual(chunks, [String(repeating: "b", count: 1000), "b"])
        XCTAssertEqual(chunks.joined(), over, "chunking must be 100% lossless")
        XCTAssertTrue(chunks.allSatisfy { $0.count <= 1000 })
    }

    func testUnbrokenTextHardSplitsWithoutLoss() {
        let unbroken = String(repeating: "x", count: 2500)
        let chunks = PasteDeliveryPolicy.chunks(for: unbroken, cli: .codex)
        XCTAssertEqual(chunks.map(\.count), [1000, 1000, 500], "no soft split point: hard cut")
        XCTAssertEqual(chunks.joined(), unbroken)
    }

    func testClaudeNewlineCapSplitsAtTwoNewlines() {
        // Three newline characters in a short prompt already force a split.
        let text = "one\ntwo\nthree\nfour"
        let chunks = PasteDeliveryPolicy.chunks(for: text, cli: .claude)
        XCTAssertEqual(chunks, ["one\ntwo\n", "three\nfour"])
        XCTAssertEqual(chunks.joined(), text, "chunking must be 100% lossless")
        for chunk in chunks {
            let newlines = chunk.reduce(0) { $0 + ($1 == "\n" ? 1 : 0) }
            XCTAssertLessThanOrEqual(newlines, 2)
        }
    }

    func testCRLFCountsAsOneNewlineAndStaysLossless() {
        let text = "a\r\nb\r\nc\r\nd"  // each "\r\n" is one Character, one newline
        let chunks = PasteDeliveryPolicy.chunks(for: text, cli: .claude)
        XCTAssertEqual(chunks.count, 2, "CRLF pairs count once, so three of them cap out")
        XCTAssertEqual(chunks.joined(), text, "chunking must be 100% lossless")
        for chunk in chunks {
            let newlines = chunk.reduce(0) { $0 + ($1 == "\r\n" ? 1 : 0) }
            XCTAssertLessThanOrEqual(newlines, 2)
        }
    }

    func testBoundarySpaceProtectionCoversLeadingAndTrailingSpaces() {
        let nbsp = "\u{00A0}"
        XCTAssertEqual(
            PasteDeliveryPolicy.protectBoundarySpaces(" hello", before: "word", after: ""),
            nbsp + "hello")
        XCTAssertEqual(
            PasteDeliveryPolicy.protectBoundarySpaces("hello ", before: "", after: "next"),
            "hello" + nbsp)
        XCTAssertEqual(
            PasteDeliveryPolicy.protectBoundarySpaces(" hello ", before: "a", after: "b"),
            nbsp + "hello" + nbsp)
        // Whitespace-only neighbours are no neighbours: the space stays plain.
        XCTAssertEqual(
            PasteDeliveryPolicy.protectBoundarySpaces(" hello ", before: "  ", after: "\n"),
            " hello ")
        XCTAssertEqual(PasteDeliveryPolicy.protectBoundarySpaces("", before: "a", after: "b"), "")
    }
}
