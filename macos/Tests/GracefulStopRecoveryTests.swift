import XCTest

@testable import PhononBar

final class GracefulStopRecoveryTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("phonon-graceful-stop-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: dir)
    }

    private func wav(samples: [Float] = [0.1, -0.1, 0.2]) -> Data {
        MicRecorder.wavPCM16(samples: samples, sampleRate: 16_000)
    }

    private func metadata(createdAt: Double = Date().timeIntervalSince1970) ->
        GracefulStopRecovery.RecoveryMetadata {
        GracefulStopRecovery.RecoveryMetadata(
            createdAt: createdAt, sampleRate: 16_000, passMode: "dictation", source: "sigterm")
    }

    // MARK: Policy

    func testDisabledAlwaysExitsImmediately() {
        XCTAssertEqual(
            GracefulStopPolicy.action(enabled: false, isRecording: true, isPolishing: true),
            .exitImmediately)
        XCTAssertEqual(
            GracefulStopPolicy.action(enabled: false, isRecording: true, isPolishing: false),
            .exitImmediately)
        XCTAssertEqual(
            GracefulStopPolicy.action(enabled: false, isRecording: false, isPolishing: true),
            .exitImmediately)
    }

    func testIdleExitsImmediately() {
        XCTAssertEqual(
            GracefulStopPolicy.action(enabled: true, isRecording: false, isPolishing: false),
            .exitImmediately)
    }

    func testRecordingFlushesAndExits() {
        XCTAssertEqual(
            GracefulStopPolicy.action(enabled: true, isRecording: true, isPolishing: false),
            .flushRecordingAndExit)
    }

    func testPolishingWaitsBounded() {
        XCTAssertEqual(
            GracefulStopPolicy.action(enabled: true, isRecording: false, isPolishing: true),
            .waitForPolishThenExit(maxWaitSeconds: 8.0))
    }

    func testRepeatedSignalExitsImmediately() {
        XCTAssertEqual(GracefulStopPolicy.repeatedSignalAction(), .exitImmediately)
    }

    // MARK: In-flight flags

    func testFlagsBeginInFlight() {
        var flags = GracefulStopFlags()
        XCTAssertFalse(flags.inFlight)
        flags.begin()
        XCTAssertTrue(flags.inFlight)
        XCTAssertFalse(flags.polishPending)
    }

    func testFlagsArmPolishWait() {
        var flags = GracefulStopFlags()
        flags.armPolishWait()
        XCTAssertTrue(flags.inFlight)
        XCTAssertTrue(flags.polishPending)
    }

    func testFlagsClearOnFinish() {
        var flags = GracefulStopFlags()
        flags.armPolishWait()
        flags.finish()
        XCTAssertEqual(flags, GracefulStopFlags())
        XCTAssertFalse(flags.inFlight)
        XCTAssertFalse(flags.polishPending)
    }

    // MARK: Persistence

    func testRoundTripReturnsExactWavAndMetadata() throws {
        let audio = wav()
        let meta = metadata()
        XCTAssertTrue(GracefulStopRecovery.savePendingAudio(wavData: audio, metadata: meta, in: dir))
        let loaded = GracefulStopRecovery.loadPending(in: dir)
        XCTAssertEqual(loaded?.wavData, audio)
        XCTAssertEqual(loaded?.metadata, meta)
        GracefulStopRecovery.clearPending(in: dir)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.wavURL(in: dir).path))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.metadataURL(in: dir).path))
        XCTAssertNil(GracefulStopRecovery.loadPending(in: dir))
    }

    // MARK: Negative controls

    func testEmptyAndInvalidWavRejectedWithoutWriting() {
        XCTAssertFalse(
            GracefulStopRecovery.savePendingAudio(wavData: Data(), metadata: metadata(), in: dir))
        XCTAssertFalse(
            GracefulStopRecovery.savePendingAudio(
                wavData: Data(repeating: 0, count: 44), metadata: metadata(), in: dir))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.wavURL(in: dir).path))
    }

    func testMissingMetadataIsIgnoredAndCleanedUp() throws {
        try wav().write(to: GracefulStopRecovery.wavURL(in: dir))
        XCTAssertNil(GracefulStopRecovery.loadPending(in: dir))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.wavURL(in: dir).path))
    }

    func testCorruptedMetadataIsIgnoredAndCleanedUp() throws {
        try wav().write(to: GracefulStopRecovery.wavURL(in: dir))
        try Data("not json".utf8).write(to: GracefulStopRecovery.metadataURL(in: dir))
        XCTAssertNil(GracefulStopRecovery.loadPending(in: dir))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.wavURL(in: dir).path))
    }

    func testCorruptedWavIsIgnoredAndCleanedUp() throws {
        try Data(repeating: 1, count: 64).write(to: GracefulStopRecovery.wavURL(in: dir))
        let raw = try JSONEncoder().encode(metadata())
        try raw.write(to: GracefulStopRecovery.metadataURL(in: dir))
        XCTAssertNil(GracefulStopRecovery.loadPending(in: dir))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.metadataURL(in: dir).path))
    }

    func testStaleRecoveryIsIgnoredAndCleanedUp() throws {
        let old = metadata(createdAt: Date().timeIntervalSince1970 - 25 * 60 * 60)
        XCTAssertTrue(GracefulStopRecovery.savePendingAudio(wavData: wav(), metadata: old, in: dir))
        XCTAssertNil(GracefulStopRecovery.loadPending(in: dir))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: GracefulStopRecovery.wavURL(in: dir).path))
    }

    // MARK: Settings decode

    private func decodeSettings(_ json: String) throws -> NativeSettings {
        try JSONDecoder().decode(NativeSettings.self, from: Data(json.utf8))
    }

    func testLegacySettingsDecodeGracefulStopOn() throws {
        XCTAssertTrue(try decodeSettings(#"{"schema_version":4}"#).gracefulStop)
    }

    func testExplicitGracefulStopFalseDecodesFalse() throws {
        XCTAssertFalse(
            try decodeSettings(#"{"schema_version":4,"graceful_stop":false}"#).gracefulStop)
    }

    func testGracefulStopFalseRoundTripsThroughJSON() throws {
        var settings = try decodeSettings(#"{"schema_version":4,"graceful_stop":true}"#)
        settings.gracefulStop = false
        let data = try JSONEncoder().encode(settings)
        let decoded = try JSONDecoder().decode(NativeSettings.self, from: data)
        XCTAssertFalse(decoded.gracefulStop)
    }
}
