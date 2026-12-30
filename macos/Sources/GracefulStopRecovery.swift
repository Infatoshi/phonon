import Foundation

/// What a `SIGTERM` should do with the pass in flight, decided from state only so
/// tests can pin every branch without audio or an engine.
enum GracefulStopPolicy {
    enum Action: Equatable {
        case exitImmediately
        case flushRecordingAndExit
        case waitForPolishThenExit(maxWaitSeconds: Double)
    }

    static let polishMaxWaitSeconds: Double = 8.0

    static func action(enabled: Bool, isRecording: Bool, isPolishing: Bool) -> Action {
        guard enabled else { return .exitImmediately }
        if isRecording { return .flushRecordingAndExit }
        if isPolishing { return .waitForPolishThenExit(maxWaitSeconds: polishMaxWaitSeconds) }
        return .exitImmediately
    }

    /// A `SIGTERM` while a stop is already in flight is an unambiguous demand
    /// to stop now: abandon the bounded wait instead of ignoring the signal.
    static func repeatedSignalAction() -> Action {
        .exitImmediately
    }
}

/// The in-flight state of a graceful stop, as pure value state so tests can pin
/// flag clearing and repeated-`SIGTERM` handling without launching the app.
struct GracefulStopFlags: Equatable {
    var inFlight = false
    /// A correction is being given its bounded wait; its final text goes to the
    /// clipboard when it lands.
    var polishPending = false

    mutating func begin() {
        inFlight = true
    }

    mutating func armPolishWait() {
        inFlight = true
        polishPending = true
    }

    /// The stop completed (or was cut short): nothing stays in flight, so a
    /// later pass is never misrouted to the clipboard and recovery is allowed.
    mutating func finish() {
        self = GracefulStopFlags()
    }
}

/// The audio a `SIGTERM` interrupted, written under Application Support and
/// corrected on the next launch. Both files are written atomically and removed
/// together: a pair with either side missing or stale is dropped, never replayed.
enum GracefulStopRecovery {
    struct RecoveryMetadata: Codable, Equatable {
        /// Seconds since 1970, so a pair left behind by a machine that was asleep
        /// (or a crash days ago) can be recognized as stale.
        var createdAt: Double
        var sampleRate: Int
        var passMode: String
        var source: String

        enum CodingKeys: String, CodingKey {
            case createdAt = "created_at"
            case sampleRate = "sample_rate"
            case passMode = "pass_mode"
            case source
        }
    }

    struct PendingRecovery: Equatable {
        var wavData: Data
        var metadata: RecoveryMetadata
    }

    static let pendingWavName = "pending-recovery.wav"
    static let pendingMetadataName = "pending-recovery.json"
    /// Older than this and the pair is not replayed: a stale dictation's text
    /// landing on the clipboard a day later would surprise, not help.
    static let maxAgeSeconds: Double = 24 * 60 * 60
    /// The pass ID the recovered audio runs under, so the bar's result handler
    /// can route its final text to the clipboard instead of the field.
    static let recoveryPassID = "recovery"

    static func wavURL(in appSupportDir: URL) -> URL {
        appSupportDir.appendingPathComponent(pendingWavName)
    }

    static func metadataURL(in appSupportDir: URL) -> URL {
        appSupportDir.appendingPathComponent(pendingMetadataName)
    }

    /// A WAV the engine can read: the RIFF/WAVE header, a `fmt ` chunk and a
    /// `data` chunk whose declared length actually fits in the bytes.
    static func isValidWav(_ data: Data) -> Bool {
        guard data.count >= 44 else { return false }
        let bytes = [UInt8](data)
        guard
            bytes[0...3].elementsEqual("RIFF".utf8),
            bytes[8...11].elementsEqual("WAVE".utf8),
            bytes[12...15].elementsEqual("fmt ".utf8),
            bytes[36...39].elementsEqual("data".utf8)
        else { return false }
        let dataSize = UInt32(bytes[40]) | (UInt32(bytes[41]) << 8)
            | (UInt32(bytes[42]) << 16) | (UInt32(bytes[43]) << 24)
        return Int(dataSize) > 0 && 44 + Int(dataSize) <= data.count
    }

    /// Writes both files atomically, or neither: the WAV is rejected before any
    /// file is touched, and a metadata write that fails removes the WAV.
    @discardableResult
    static func savePendingAudio(
        wavData: Data, metadata: RecoveryMetadata, in appSupportDir: URL
    ) -> Bool {
        guard isValidWav(wavData) else { return false }
        do {
            try FileManager.default.createDirectory(
                at: appSupportDir, withIntermediateDirectories: true)
            try wavData.write(to: wavURL(in: appSupportDir), options: .atomic)
            let encoded = try JSONEncoder().encode(metadata)
            try encoded.write(to: metadataURL(in: appSupportDir), options: .atomic)
            return true
        } catch {
            NSLog("phonon graceful-stop: saving recovery audio failed: \(error.localizedDescription)")
            clearPending(in: appSupportDir)
            return false
        }
    }

    /// The pair only when both files are present, valid and fresh; anything else
    /// is removed so the next launch starts clean.
    static func loadPending(in appSupportDir: URL, now: Date = Date()) -> PendingRecovery? {
        let wav = wavURL(in: appSupportDir)
        let metadata = metadataURL(in: appSupportDir)
        guard FileManager.default.fileExists(atPath: wav.path),
            FileManager.default.fileExists(atPath: metadata.path)
        else {
            // One side alone (a crash between the two writes) is not recoverable.
            clearPending(in: appSupportDir)
            return nil
        }
        func clean() -> PendingRecovery? {
            clearPending(in: appSupportDir)
            return nil
        }
        guard let wavData = try? Data(contentsOf: wav), isValidWav(wavData) else { return clean() }
        guard let raw = try? Data(contentsOf: metadata),
            let decoded = try? JSONDecoder().decode(RecoveryMetadata.self, from: raw)
        else { return clean() }
        guard now.timeIntervalSince1970 - decoded.createdAt <= maxAgeSeconds else {
            return clean()
        }
        return PendingRecovery(wavData: wavData, metadata: decoded)
    }

    static func clearPending(in appSupportDir: URL) {
        try? FileManager.default.removeItem(at: wavURL(in: appSupportDir))
        try? FileManager.default.removeItem(at: metadataURL(in: appSupportDir))
    }
}
