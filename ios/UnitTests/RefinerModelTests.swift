import CryptoKit
import XCTest

/// The refiner's pin and its stage-2 download policy (RefinerModel.swift): the pin Android ships, the Wi-Fi gate
/// and the remembered mobile-data override, pause on a metered network and resume from the part, the marker that
/// spares a rehash at startup, and what loadRefiner does with each state of Documents/refiner.gguf. Network-free:
/// the downloads run against the in-process TestServer.
final class RefinerModelTests: XCTestCase {
    private var server: TestServer!
    private var root: URL!
    private let fm = FileManager.default

    override func setUpWithError() throws {
        server = try TestServer()
        XCTAssertNotEqual(server.port, 0)
        root = fm.temporaryDirectory.appendingPathComponent("refiner-\(UUID().uuidString)")
    }

    override func tearDownWithError() throws {
        try? fm.removeItem(at: root)
        server = nil
    }

    private func blob(_ n: Int) -> Data { Data((0..<n).map { UInt8(truncatingIfNeeded: $0 &* 13 &+ 5) }) }

    private func sha(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }

    private func pinned(_ data: Data) -> ModelFile {
        server.set("refiner.gguf", data)
        return ModelFile(path: "refiner.gguf", url: server.url("refiner.gguf"), sha256: sha(data), size: Int64(data.count))
    }

    private func store() -> ModelStore { ModelStore(root: root, sleep: { _ in }) }

    private func partURL(_ f: ModelFile) -> URL { root.appendingPathComponent(".partial").appendingPathComponent(f.path) }

    private func place(_ d: Data, at url: URL) throws {
        try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try d.write(to: url)
    }

    private let big: UInt64 = 8 << 30
    private let small: UInt64 = 3 << 30 - (200 << 20)  // an iPhone SE 2 reports about 2.8 GB

    // MARK: pin

    func testPinIsAndroidsCleanRoomLightV2c() {
        let f = RefinerModel.file
        XCTAssertEqual(f.url.absoluteString,
                       "https://huggingface.co/Infatoshi/phonon-refiner-1.7b/resolve/72db57266d029d3c3499db9aab7683c2582c5e29/"
                       + "phonon-refiner-1.7b-Q4_K_S-e4.gguf")
        XCTAssertEqual(f.size, 988_453_728)
        XCTAssertEqual(f.sha256, "ffe3cfea0badede278bda9a9a54a3717c27e69d6f755b8c340045ca77f388740")
        XCTAssertEqual(f.path, "refiner.gguf")  // the Documents path a sideload has always used
    }

    func testMemoryGate() {
        XCTAssertTrue(RefinerModel.wantsDownload(physicalMemory: 6 << 30))
        XCTAssertTrue(RefinerModel.wantsDownload(physicalMemory: 3_700 << 20))  // a 4 GB iPhone
        XCTAssertFalse(RefinerModel.wantsDownload(physicalMemory: small))
    }

    // MARK: Wi-Fi gate and the mobile-data override

    func testUnmeteredMeansSatisfiedNotExpensiveNotConstrained() {
        XCTAssertTrue(NetworkGate.unmetered(satisfied: true, isExpensive: false, isConstrained: false))
        XCTAssertFalse(NetworkGate.unmetered(satisfied: true, isExpensive: true, isConstrained: false))   // cellular
        XCTAssertFalse(NetworkGate.unmetered(satisfied: true, isExpensive: false, isConstrained: true))   // Low Data
        XCTAssertFalse(NetworkGate.unmetered(satisfied: false, isExpensive: false, isConstrained: false)) // offline
    }

    func testCellularOverrideIsRememberedAndOpensTheGate() throws {
        let suite = "phonon.tests.\(UUID().uuidString)"
        let d = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { d.removePersistentDomain(forName: suite) }
        XCTAssertFalse(RefinerModel.cellularAllowed(d))
        RefinerModel.allowCellular(d)
        XCTAssertTrue(RefinerModel.cellularAllowed(d))
        XCTAssertTrue(RefinerModel.cellularAllowed(try XCTUnwrap(UserDefaults(suiteName: suite))))  // a later launch

        let gate = NetworkGate(unmetered: false, cellularAllowed: false)
        XCTAssertFalse(gate.allowed)
        gate.allowCellular()
        XCTAssertTrue(gate.allowed)
        gate.setUnmetered(false)  // leaving Wi-Fi does not undo the user's tap
        XCTAssertTrue(gate.allowed)
        XCTAssertTrue(NetworkGate(unmetered: false, cellularAllowed: RefinerModel.cellularAllowed(d)).allowed)
    }

    func testAwaitAllowedWakesOnWifiAndOnCancel() async {
        let gate = NetworkGate()
        let waiter = Task { await gate.awaitAllowed(); return gate.allowed }
        try? await Task.sleep(nanoseconds: 50_000_000)
        gate.setUnmetered(true)
        let opened = await waiter.value
        XCTAssertTrue(opened)

        let closed = NetworkGate()
        let cancelled = Task { await closed.awaitAllowed(); return closed.allowed }
        try? await Task.sleep(nanoseconds: 50_000_000)
        cancelled.cancel()
        let stillClosed = await cancelled.value
        XCTAssertFalse(stillClosed)
    }

    func testWaitsForWifiBeforeAnyRequestThenDownloads() async throws {
        let data = blob(250_000)
        let f = pinned(data)
        let s = store()
        let gate = NetworkGate()
        let waited = expectation(description: "onWaiting")
        let run = Task { try await s.ensureWhenAllowed([f], gate: gate, onWaiting: { waited.fulfill() }) }
        await fulfillment(of: [waited], timeout: 5)
        XCTAssertTrue(server.requests.isEmpty, "nothing is fetched on a metered network")
        gate.setUnmetered(true)
        try await run.value
        XCTAssertTrue(s.isReady(f))
        XCTAssertEqual(try Data(contentsOf: s.file(f)), data)
        XCTAssertEqual(server.requests.count, 1)
    }

    func testMeteredMidDownloadPausesThenResumesFromThePart() async throws {
        let data = blob(400_000)
        let f = pinned(data)
        let s = store()
        let gate = NetworkGate(unmetered: true)
        // the first response stops after 120 KB and the network turns metered before the connection closes
        // (a short pause first, so the client has written the bytes it received before it sees the gate close)
        server.cut(after: [120_000]) { _ in
            Thread.sleep(forTimeInterval: 0.3)
            gate.setUnmetered(false)
        }
        let waited = expectation(description: "onWaiting after the pause")
        let run = Task { try await s.ensureWhenAllowed([f], gate: gate, onWaiting: { waited.fulfill() }) }
        await fulfillment(of: [waited], timeout: 10)
        let have = (try? fm.attributesOfItem(atPath: partURL(f).path)[.size] as? NSNumber)?.int64Value ?? 0
        XCTAssertGreaterThan(have, 0, "the part keeps what arrived")
        XCTAssertFalse(s.isReady(f))
        let before = server.requests.count
        gate.setUnmetered(true)
        try await run.value
        XCTAssertTrue(s.isReady(f))
        XCTAssertEqual(try Data(contentsOf: s.file(f)), data)
        let resumed = server.requests.dropFirst(before)
        XCTAssertEqual(resumed.first?.range, "bytes=\(have)-", "resumes from the part, not from zero")
    }

    func testCompletePartNeedsNoNetwork() async throws {
        let data = blob(90_000)
        let f = pinned(data)
        try place(data, at: partURL(f))
        let s = store()
        let gate = NetworkGate()  // metered, no override
        try await s.ensureWhenAllowed([f], gate: gate, onWaiting: { XCTFail("a complete part does not wait") })
        XCTAssertTrue(s.isReady(f))
        XCTAssertTrue(server.requests.isEmpty)
    }

    // MARK: marker and plan

    func testVerifiedMarkerIsTrustedWithoutRehashing() async throws {
        let data = blob(120_000)
        let f = pinned(data)
        let s = store()
        try await s.ensure([f])
        XCTAssertTrue(fm.fileExists(atPath: root.appendingPathComponent(".verified/refiner.gguf").path))
        // same size, other bytes: readiness reads the marker and the size, never the 988 MB of content
        try Data(repeating: 0, count: data.count).write(to: s.file(f))
        XCTAssertTrue(s.isReady(f))
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: big, file: f), .load)
    }

    func testPlanForEachStateOfDocumentsRefiner() throws {
        let data = blob(64_000)
        let f = pinned(data)
        let s = store()
        XCTAssertEqual(RefinerModel.plan(supported: false, store: s, physicalMemory: big, file: f), .unsupported)
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: big, file: f), .download)
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: small, file: f), .skip)

        // a developer's sideload of another size loads as it is, whatever the RAM
        try place(blob(10_000), at: s.file(f))
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: small, file: f), .loadSideloaded)

        // the pinned size with no marker: hashed once; a mismatch leaves the file and writes no marker
        try place(Data(repeating: 1, count: data.count), at: s.file(f))
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: big, file: f), .verify)
        XCTAssertFalse(s.verifyInPlace(f))
        XCTAssertTrue(fm.fileExists(atPath: s.file(f).path))
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: big, file: f), .verify)

        // the real bytes: verified once, marked, and from then on a plain load
        try place(data, at: s.file(f))
        XCTAssertTrue(s.verifyInPlace(f))
        XCTAssertEqual(RefinerModel.plan(supported: true, store: s, physicalMemory: big, file: f), .load)
        XCTAssertTrue(server.requests.isEmpty)
    }
}
