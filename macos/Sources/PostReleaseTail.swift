/// Adaptive post-release audio tail state machine.
///
/// After push-to-talk key-up, continues capturing audio until either enough consecutive
/// quiet blocks arrive (early stop) or the hard duration cap is reached. Active speech
/// resets the quiet-block streak so trailing syllables are not clipped.
struct PostReleaseTailState {
    enum StopReason: Equatable {
        case quiet
        case capReached
    }

    enum Decision: Equatable {
        case continueListening
        case stop(reason: StopReason)
    }

    /// Whisper-mode adaptive quiet threshold: scales down with the utterance's actual speech
    /// RMS (`max(-58.0, speechLevelDb - 14.0)` clamped at or below `-42.0 dB`) so quiet or
    /// whispered speech tails are never clipped by a hardcoded `-45.0 dB` gate.
    static func adaptiveQuietThresholdDb(speechLevelDb: Double?) -> Double {
        guard let speechLevelDb, speechLevelDb.isFinite else { return -45.0 }
        return min(-42.0, max(-58.0, speechLevelDb - 14.0))
    }

    let quietThresholdDb: Double
    let requiredQuietBlocks: Int
    let maxDurationMs: Int
    let blockDurationMs: Int

    private(set) var activeQuietThresholdDb: Double
    private(set) var isActive: Bool = false
    private(set) var elapsedMs: Int = 0
    private var consecutiveQuietBlocks: Int = 0

    init(
        quietThresholdDb: Double = -45.0,
        requiredQuietBlocks: Int = 2,
        maxDurationMs: Int = 180,
        blockDurationMs: Int = 40
    ) {
        self.quietThresholdDb = quietThresholdDb
        self.activeQuietThresholdDb = quietThresholdDb
        self.requiredQuietBlocks = max(1, requiredQuietBlocks)
        self.maxDurationMs = max(0, maxDurationMs)
        self.blockDurationMs = max(1, blockDurationMs)
    }

    mutating func begin() {
        activeQuietThresholdDb = quietThresholdDb
        isActive = true
        elapsedMs = 0
        consecutiveQuietBlocks = 0
    }

    mutating func begin(speechLevelDb: Double?) {
        activeQuietThresholdDb = Self.adaptiveQuietThresholdDb(speechLevelDb: speechLevelDb)
        isActive = true
        elapsedMs = 0
        consecutiveQuietBlocks = 0
    }

    mutating func reset() {
        activeQuietThresholdDb = quietThresholdDb
        isActive = false
        elapsedMs = 0
        consecutiveQuietBlocks = 0
    }

    mutating func feedBlock(rmsDb: Double) -> Decision {
        guard isActive else {
            return .stop(reason: .quiet)
        }

        elapsedMs += blockDurationMs

        if rmsDb < activeQuietThresholdDb {
            consecutiveQuietBlocks += 1
            if consecutiveQuietBlocks >= requiredQuietBlocks {
                isActive = false
                return .stop(reason: .quiet)
            }
        } else {
            consecutiveQuietBlocks = 0
        }

        if elapsedMs >= maxDurationMs {
            isActive = false
            return .stop(reason: .capReached)
        }

        return .continueListening
    }
}
