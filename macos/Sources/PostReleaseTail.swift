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

    let quietThresholdDb: Double
    let requiredQuietBlocks: Int
    let maxDurationMs: Int
    let blockDurationMs: Int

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
        self.requiredQuietBlocks = max(1, requiredQuietBlocks)
        self.maxDurationMs = max(0, maxDurationMs)
        self.blockDurationMs = max(1, blockDurationMs)
    }

    mutating func begin() {
        isActive = true
        elapsedMs = 0
        consecutiveQuietBlocks = 0
    }

    mutating func reset() {
        isActive = false
        elapsedMs = 0
        consecutiveQuietBlocks = 0
    }

    mutating func feedBlock(rmsDb: Double) -> Decision {
        guard isActive else {
            return .stop(reason: .quiet)
        }

        elapsedMs += blockDurationMs

        if rmsDb < quietThresholdDb {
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
