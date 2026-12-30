import AppKit
import Darwin
import XCTest

@testable import PhononBar

/// A host that records what the coordinator asked of it; the test plays the pipeline.
@MainActor
private final class FakeCaptureHost: CaptureHost {
    var phononVersion = "9.9.9-test"
    var keyboardDictationActive = false
    var beginResult: Result<Int, CaptureFailure> = .success(12)
    private(set) var begun: [CaptureBegin] = []
    private(set) var ended: [String] = []
    private(set) var cancelled: [String] = []

    func beginDeliveredCapture(_ request: CaptureBegin) -> Result<Int, CaptureFailure> {
        begun.append(request)
        return beginResult
    }

    func endDeliveredCapture(id: String) { ended.append(id) }
    func cancelDeliveredCapture(id: String) { cancelled.append(id) }
}

private func line(_ json: String) -> Data { Data(json.utf8) }

// MARK: - Framing and messages

final class CaptureFramingTests: XCTestCase {
    func testSplitsLinesAcrossChunksAndSkipsBlankLines() {
        var framer = LineFramer(maxLineBytes: 64)
        XCTAssertEqual(framer.append(Data(#"{"op":"hel"#.utf8)), [])
        let lines = framer.append(Data("lo\"}\r\n\n{\"op\":\"x\"}\n{\"par".utf8))
        XCTAssertEqual(lines?.map { String(decoding: $0, as: UTF8.self) }, [
            #"{"op":"hello"}"#, #"{"op":"x"}"#,
        ])
        XCTAssertEqual(
            framer.append(Data("tial\"}\n".utf8))?.map { String(decoding: $0, as: UTF8.self) },
            [#"{"partial"}"#])
    }

    func testOverlongLineOverflowsBeforeItsNewlineArrives() {
        var framer = LineFramer(maxLineBytes: 8)
        XCTAssertNil(framer.append(Data(repeating: 0x61, count: 9)))
        var complete = LineFramer(maxLineBytes: 8)
        XCTAssertNil(complete.append(Data("aaaaaaaaa\n".utf8)))
    }

    func testExactLineLengthBoundaryIsAcceptedAndOneByteMoreOverflows() {
        var exact = LineFramer(maxLineBytes: 8)
        XCTAssertEqual(
            exact.append(Data("12345678\n".utf8))?.map { String(decoding: $0, as: UTF8.self) },
            ["12345678"])

        // A line exactly at the limit may sit buffered before its newline.
        var buffered = LineFramer(maxLineBytes: 8)
        XCTAssertEqual(buffered.append(Data("12345678".utf8)), [])
        XCTAssertNil(buffered.append(Data("9".utf8)), "one buffered byte over the limit overflows")

        var over = LineFramer(maxLineBytes: 8)
        XCTAssertNil(over.append(Data("123456789\n".utf8)))
    }

    func testNonFiniteAndOutOfRangeLevelsClampIntoUnitRange() {
        XCTAssertEqual(CaptureProtocol.level(id: "nan", level: Double.nan)["level"] as? Double, 0)
        // Any non-finite level (NaN or an infinity) reads as silence, 0.
        XCTAssertEqual(CaptureProtocol.level(id: "inf", level: Double.infinity)["level"] as? Double, 0)
        XCTAssertEqual(CaptureProtocol.level(id: "-inf", level: -Double.infinity)["level"] as? Double, 0)
        XCTAssertEqual(CaptureProtocol.level(id: "over", level: 2)["level"] as? Double, 1)
        XCTAssertEqual(CaptureProtocol.level(id: "under", level: -1)["level"] as? Double, 0)
        XCTAssertEqual(
            CaptureProtocol.level(id: "ok", level: 0.426)["level"] as? Double ?? -1, 0.426,
            accuracy: 1e-9)
    }

    func testEncodeIsOneCompactLineEvenWithNewlinesInText() throws {
        let data = CaptureProtocol.encode(
            CaptureProtocol.partial(id: "c1", seq: 3, text: "one\ntwo https://a.b/c"))
        XCTAssertEqual(data.last, 0x0A)
        XCTAssertEqual(data.filter { $0 == 0x0A }.count, 1)
        let json = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data.dropLast()) as? [String: Any])
        XCTAssertEqual(json["op"] as? String, "partial")
        XCTAssertEqual(json["seq"] as? Int, 3)
        XCTAssertEqual(json["text"] as? String, "one\ntwo https://a.b/c")
        XCTAssertTrue(String(decoding: data, as: UTF8.self).contains("https://a.b/c"))
    }

    func testParsesTheSpecMessages() {
        XCTAssertEqual(
            try CaptureProtocol.parse(line(#"{"op":"hello","v":1,"client":"studiod"}"#)).get(),
            .hello(version: 1, client: "studiod"))
        XCTAssertEqual(
            try CaptureProtocol.parse(
                line(
                    #"{"op":"capture.begin","id":"c_0193","sink":"deliver","pill":"command","context":["app","window","selection","url","future"]}"#
                )
            ).get(),
            .begin(
                CaptureBegin(
                    id: "c_0193", pill: .command, context: [.app, .window, .selection, .url]),
                sink: "deliver"))
        XCTAssertEqual(
            try CaptureProtocol.parse(line(#"{"op":"capture.end","id":"c_0193"}"#)).get(),
            .end(id: "c_0193"))
        XCTAssertEqual(
            try CaptureProtocol.parse(line(#"{"op":"capture.cancel","id":"c_0193"}"#)).get(),
            .cancel(id: "c_0193"))
    }

    func testRejectsMalformedRequests() {
        func code(_ json: String) -> String? {
            if case .failure(let error) = CaptureProtocol.parse(line(json)) { return error.code }
            return nil
        }
        XCTAssertEqual(code("not json"), "bad_json")
        XCTAssertEqual(code("[1,2]"), "bad_json")
        XCTAssertEqual(code(#"{"id":"c1"}"#), "bad_request")
        XCTAssertEqual(code(#"{"op":"capture.end"}"#), "bad_request")
        XCTAssertEqual(code(#"{"op":"capture.begin","id":"c1","sink":"deliver","pill":"neon"}"#), "bad_request")
        XCTAssertEqual(code(#"{"op":"capture.paste","id":"c1"}"#), "unknown_op")
    }
}

// MARK: - State machine

@MainActor
final class CaptureCoordinatorTests: XCTestCase {
    private var host: FakeCaptureHost!
    private var sent: [(client: Int, message: [String: Any])] = []
    private var coordinator: CaptureCoordinator!

    override func setUp() async throws {
        host = FakeCaptureHost()
        sent = []
        coordinator = CaptureCoordinator(host: host) { [unowned self] client, message in
            self.sent.append((client, message))
        }
    }

    private func ops(for client: Int = 1) -> [String] {
        sent.filter { $0.client == client }.compactMap { $0.message["op"] as? String }
    }

    private func last(for client: Int = 1) -> [String: Any] {
        sent.last { $0.client == client }?.message ?? [:]
    }

    private func hello(_ client: Int = 1) {
        coordinator.receive(line(#"{"op":"hello","v":1,"client":"test"}"#), from: client)
    }

    private func begin(_ id: String, client: Int = 1, pill: String = "command") {
        coordinator.receive(
            line(
                #"{"op":"capture.begin","id":"\#(id)","sink":"deliver","pill":"\#(pill)","context":["app","url"]}"#
            ), from: client)
    }

    func testHelloReportsVersionAndRejectsOtherVersions() {
        hello()
        XCTAssertEqual(last()["op"] as? String, "hello.ok")
        XCTAssertEqual(last()["v"] as? Int, 1)
        XCTAssertEqual(last()["phonon"] as? String, "9.9.9-test")
        coordinator.receive(line(#"{"op":"hello","v":2}"#), from: 2)
        XCTAssertEqual(last(for: 2)["code"] as? String, "version")
    }

    func testBeginBeforeHelloIsRefused() {
        begin("c1")
        XCTAssertEqual(last()["code"] as? String, "hello_required")
        XCTAssertTrue(host.begun.isEmpty)
    }

    func testOnlyTheDeliverSinkIsAccepted() {
        hello()
        coordinator.receive(
            line(#"{"op":"capture.begin","id":"c1","sink":"paste"}"#), from: 1)
        XCTAssertEqual(last()["code"] as? String, "unsupported_sink")
        XCTAssertEqual(last()["id"] as? String, "c1")
        XCTAssertTrue(host.begun.isEmpty)
    }

    func testFullCaptureBeginPartialEndFinal() {
        hello()
        begin("c1")
        XCTAssertEqual(host.begun, [CaptureBegin(id: "c1", pill: .command, context: [.app, .url])])
        XCTAssertEqual(last()["op"] as? String, "capture.started")
        XCTAssertEqual(last()["mic_ms"] as? Int, 12)
        coordinator.capturePartial(id: "c1", text: "turn the")
        coordinator.capturePartial(id: "c1", text: "turn the volume")
        coordinator.capturePartial(id: "other", text: "ignored")
        XCTAssertEqual(last()["seq"] as? Int, 2)
        XCTAssertEqual(last()["text"] as? String, "turn the volume")
        coordinator.receive(line(#"{"op":"capture.end","id":"c1"}"#), from: 1)
        XCTAssertEqual(host.ended, ["c1"])
        // a second end while it finishes is not a second capture
        coordinator.receive(line(#"{"op":"capture.end","id":"c1"}"#), from: 1)
        XCTAssertEqual(host.ended, ["c1"])
        XCTAssertEqual(last()["code"] as? String, "unknown_id")
        coordinator.captureFinished(
            id: "c1",
            CaptureFinal(
                text: "Turn the volume down a bit.", raw: "turn the volume down a bit",
                asrMs: 61, refineMs: 40, context: ["app": "com.google.Chrome"]))
        let final = last()
        XCTAssertEqual(final["op"] as? String, "final")
        XCTAssertEqual(final["text"] as? String, "Turn the volume down a bit.")
        XCTAssertEqual(final["raw"] as? String, "turn the volume down a bit")
        XCTAssertEqual(final["asr_ms"] as? Int, 61)
        XCTAssertEqual(final["refine_ms"] as? Int, 40)
        XCTAssertEqual(final["context"] as? [String: String], ["app": "com.google.Chrome"])
        XCTAssertFalse(coordinator.isCapturing)
        XCTAssertEqual(
            ops(), ["hello.ok", "capture.started", "partial", "partial", "error", "final"])
    }

    func testEmptySpeechStillEndsInAFinalWithEmptyText() {
        hello()
        begin("c1")
        coordinator.receive(line(#"{"op":"capture.end","id":"c1"}"#), from: 1)
        coordinator.captureFinished(
            id: "c1", CaptureFinal(text: "", raw: "", asrMs: 0, refineMs: 0, context: [:]))
        XCTAssertEqual(last()["op"] as? String, "final")
        XCTAssertEqual(last()["text"] as? String, "")
    }

    func testBusyWhileKeyboardDictationIsActiveAndItIsNotInterrupted() {
        hello()
        host.keyboardDictationActive = true
        begin("c1")
        XCTAssertEqual(last()["op"] as? String, "error")
        XCTAssertEqual(last()["code"] as? String, "busy")
        XCTAssertEqual(last()["id"] as? String, "c1")
        XCTAssertTrue(host.begun.isEmpty)
        XCTAssertTrue(host.cancelled.isEmpty)
        XCTAssertTrue(host.ended.isEmpty)
    }

    func testSecondCaptureIsBusyAndNeverMerges() {
        hello(1)
        hello(2)
        begin("c1", client: 1)
        begin("c2", client: 2)
        XCTAssertEqual(last(for: 2)["code"] as? String, "busy")
        begin("c3", client: 1)
        XCTAssertEqual(last(for: 1)["code"] as? String, "busy")
        XCTAssertEqual(host.begun.map(\.id), ["c1"])
        // another client cannot end or cancel it
        coordinator.receive(line(#"{"op":"capture.cancel","id":"c1"}"#), from: 2)
        XCTAssertEqual(last(for: 2)["code"] as? String, "unknown_id")
        XCTAssertTrue(host.cancelled.isEmpty)
    }

    func testCancelAbortsAndLateResultsAreDropped() {
        hello()
        begin("c1")
        coordinator.receive(line(#"{"op":"capture.cancel","id":"c1"}"#), from: 1)
        XCTAssertEqual(host.cancelled, ["c1"])
        XCTAssertEqual(last()["op"] as? String, "cancelled")
        let count = sent.count
        coordinator.capturePartial(id: "c1", text: "late")
        coordinator.captureFinished(
            id: "c1", CaptureFinal(text: "late", raw: "late", asrMs: 1, refineMs: 1, context: [:]))
        XCTAssertEqual(sent.count, count)
        // and the next capture may begin
        begin("c2")
        XCTAssertEqual(last()["op"] as? String, "capture.started")
    }

    func testCancelWhileFinishing() {
        hello()
        begin("c1")
        coordinator.receive(line(#"{"op":"capture.end","id":"c1"}"#), from: 1)
        coordinator.receive(line(#"{"op":"capture.cancel","id":"c1"}"#), from: 1)
        XCTAssertEqual(host.cancelled, ["c1"])
        XCTAssertFalse(coordinator.isCapturing)
    }

    func testMicFailureIsAnErrorAndFreesTheSlot() {
        hello()
        host.beginResult = .failure(.mic)
        begin("c1")
        XCTAssertEqual(last()["code"] as? String, "mic")
        XCTAssertFalse(coordinator.isCapturing)
    }

    func testHostFailureReachesTheClient() {
        hello()
        begin("c1")
        coordinator.captureFailed(id: "c1", code: "preempted")
        XCTAssertEqual(last()["op"] as? String, "error")
        XCTAssertEqual(last()["code"] as? String, "preempted")
        XCTAssertFalse(coordinator.isCapturing)
    }

    func testDisconnectCancelsTheClientsCapture() {
        hello()
        begin("c1")
        coordinator.clientDisconnected(1)
        XCTAssertEqual(host.cancelled, ["c1"])
        XCTAssertFalse(coordinator.isCapturing)
        // a reconnect must say hello again
        begin("c2")
        XCTAssertEqual(last()["code"] as? String, "hello_required")
    }

    func testBadLinesGetErrorsNotCrashes() {
        coordinator.receive(line("{oops"), from: 1)
        XCTAssertEqual(last()["code"] as? String, "bad_json")
        coordinator.receive(line(#"{"op":"nope","id":"x"}"#), from: 1)
        XCTAssertEqual(last()["code"] as? String, "unknown_op")
        XCTAssertEqual(last()["id"] as? String, "x")
    }
}

// MARK: - Zero paste

@MainActor
final class CaptureZeroPasteTests: XCTestCase {
    override func tearDown() async throws {
        PasteGuard.deliveredCaptureActive = false
    }

    func testTyperRefusesWhileADeliveredCaptureIsOpen() {
        let before = NSPasteboard.general.changeCount
        PasteGuard.deliveredCaptureActive = true
        XCTAssertThrowsError(try Typer.emit("must not paste", target: nil)) { error in
            XCTAssertEqual((error as NSError).code, 4)
        }
        XCTAssertThrowsError(try Typer.emit("", target: nil, restoreClipboard: true))
        XCTAssertEqual(NSPasteboard.general.changeCount, before)
    }

    func testFiftyCapturesOverTheSocketLeaveTheClipboardAlone() throws {
        let harness = try SocketHarness()
        defer { harness.stop() }
        let before = NSPasteboard.general.changeCount
        let client = try harness.connect()
        defer { close(client) }
        try harness.sendLine(client, #"{"op":"hello","v":1,"client":"test"}"#)
        XCTAssertEqual(try harness.readMessage(client)["op"] as? String, "hello.ok")
        for index in 0..<50 {
            try harness.sendLine(
                client, #"{"op":"capture.begin","id":"c\#(index)","sink":"deliver","pill":"command"}"#)
            XCTAssertEqual(try harness.readMessage(client)["op"] as? String, "capture.started")
            try harness.sendLine(client, #"{"op":"capture.end","id":"c\#(index)"}"#)
            harness.spin(until: { harness.host.ended.count == index + 1 })
            harness.coordinator.captureFinished(
                id: "c\(index)",
                CaptureFinal(text: "Text \(index).", raw: "text \(index)", asrMs: 1, refineMs: 1, context: [:]))
            let final = try harness.readMessage(client)
            XCTAssertEqual(final["op"] as? String, "final")
            XCTAssertEqual(final["text"] as? String, "Text \(index).")
        }
        XCTAssertEqual(NSPasteboard.general.changeCount, before)
    }

    func testDeniedTargetReportsNoReadFields() {
        let denied = DictationTarget(
            bundleID: "org.whispersystems.signal-desktop", name: "Signal", urlHost: nil, denied: true)
        let context = CaptureContextSnapshot.fields(
            requested: [.app, .window, .selection, .url], target: denied,
            windowTitle: "Chat with Alice", selection: "secret", url: URL(string: "https://x.y/z"))
        XCTAssertEqual(context, ["app": "org.whispersystems.signal-desktop"])

        let allowed = DictationTarget(
            bundleID: "com.google.Chrome", name: "Chrome", urlHost: "github.com", denied: false)
        XCTAssertEqual(
            CaptureContextSnapshot.fields(
                requested: [.app, .window, .selection, .url], target: allowed,
                windowTitle: "PR #212", selection: "",
                url: URL(string: "https://github.com/o/r/pull/212")),
            [
                "app": "com.google.Chrome", "window": "PR #212", "selection": "",
                "url": "https://github.com/o/r/pull/212",
            ])
        // only what was asked; an unreadable field is left out, a non-web URL too
        XCTAssertEqual(
            CaptureContextSnapshot.fields(
                requested: [.window, .url], target: allowed, windowTitle: nil, selection: nil,
                url: URL(string: "file:///etc/hosts")),
            [:])
        let unknown = DictationTarget(bundleID: nil, name: nil, urlHost: nil, denied: true)
        XCTAssertEqual(
            CaptureContextSnapshot.fields(
                requested: [.app], target: unknown, windowTitle: nil, selection: nil, url: nil),
            [:])
    }
}

// MARK: - Socket

@MainActor
private final class SocketHarness {
    let path: String
    let host = FakeCaptureHost()
    let server: CaptureSocketServer
    let coordinator: CaptureCoordinator
    private var buffers: [Int32: Data] = [:]

    init(path: String? = nil) throws {
        // sun_path holds 104 bytes; the test temp directory can be longer.
        self.path = path ?? "/tmp/phonon-cs-\(getpid())-\(UInt32.random(in: 0...UInt32.max)).sock"
        (server, coordinator) = try CaptureSocketServer.serve(host: host, path: self.path)
    }

    func stop() { server.stop() }

    func spin(seconds: TimeInterval = 2, until done: () -> Bool) {
        let deadline = Date().addingTimeInterval(seconds)
        while !done() && Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.002))
        }
    }

    func connect() throws -> Int32 {
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard result == 0 else {
            close(fd)
            throw NSError(domain: "test", code: Int(errno))
        }
        return fd
    }

    /// Writes without blocking, spinning the run loop while the server drains its side.
    func sendLine(_ fd: Int32, _ text: String) throws {
        _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)
        let data = Array((text + "\n").utf8)
        var offset = 0
        let deadline = Date().addingTimeInterval(2)
        while offset < data.count {
            let written = data[offset...].withUnsafeBytes { write(fd, $0.baseAddress, $0.count) }
            if written > 0 {
                offset += written
            } else if errno == EAGAIN, Date() < deadline {
                RunLoop.main.run(until: Date().addingTimeInterval(0.002))
            } else {
                throw NSError(domain: "test", code: Int(errno))
            }
        }
    }

    /// The next message from Phonon, spinning the main run loop so the server runs.
    func readMessage(_ fd: Int32, timeout: TimeInterval = 2) throws -> [String: Any] {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if let newline = buffers[fd, default: Data()].firstIndex(of: 0x0A) {
                let buffer = buffers[fd]!
                let line = buffer[buffer.startIndex..<newline]
                buffers[fd] = Data(buffer[buffer.index(after: newline)...])
                return try XCTUnwrap(JSONSerialization.jsonObject(with: line) as? [String: Any])
            }
            RunLoop.main.run(until: Date().addingTimeInterval(0.002))
            var chunk = [UInt8](repeating: 0, count: 4096)
            let count = chunk.withUnsafeMutableBytes {
                recv(fd, $0.baseAddress, $0.count, MSG_DONTWAIT)
            }
            if count > 0 { buffers[fd, default: Data()].append(contentsOf: chunk[0..<count]) }
            if count == 0 { throw NSError(domain: "test", code: -1, userInfo: [NSLocalizedDescriptionKey: "closed"]) }
        }
        throw NSError(domain: "test", code: -2, userInfo: [NSLocalizedDescriptionKey: "timeout"])
    }

    /// Whether Phonon closed the connection (EOF) within the timeout.
    func isClosed(_ fd: Int32, timeout: TimeInterval = 2) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.002))
            var byte: UInt8 = 0
            let count = recv(fd, &byte, 1, MSG_DONTWAIT)
            if count == 0 { return true }
            if count < 0 && errno != EAGAIN { return true }
        }
        return false
    }
}

@MainActor
final class CaptureSocketServerTests: XCTestCase {
    func testSocketIsOwnerOnlyAndRemovedOnStop() throws {
        let harness = try SocketHarness()
        var info = stat()
        XCTAssertEqual(lstat(harness.path, &info), 0)
        XCTAssertEqual(info.st_mode & S_IFMT, S_IFSOCK)
        XCTAssertEqual(info.st_mode & 0o777, 0o600)
        harness.stop()
        XCTAssertNotEqual(lstat(harness.path, &info), 0)
    }

    func testStaleSocketFromAnEarlierRunIsReplaced() throws {
        let path = "/tmp/phonon-cs-stale-\(getpid()).sock"
        // a socket file nobody listens on, as a crash leaves it
        let stale = socket(AF_UNIX, SOCK_STREAM, 0)
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        unlink(path)
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(stale, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        XCTAssertEqual(bound, 0)
        close(stale)

        let harness = try SocketHarness(path: path)
        defer { harness.stop() }
        let client = try harness.connect()
        defer { close(client) }
        try harness.sendLine(client, #"{"op":"hello","v":1,"client":"test"}"#)
        XCTAssertEqual(try harness.readMessage(client)["op"] as? String, "hello.ok")
    }

    func testARegularFileAtThePathIsLeftAlone() throws {
        let path = "/tmp/phonon-cs-file-\(getpid()).sock"
        FileManager.default.createFile(atPath: path, contents: Data("keep".utf8))
        defer { unlink(path) }
        XCTAssertThrowsError(try SocketHarness(path: path))
        XCTAssertEqual(FileManager.default.contents(atPath: path), Data("keep".utf8))
    }

    func testRoundTripOverTheSocket() throws {
        let harness = try SocketHarness()
        defer { harness.stop() }
        let client = try harness.connect()
        defer { close(client) }
        // two messages in one write, the second split across writes
        try harness.sendLine(
            client,
            #"{"op":"hello","v":1,"client":"studiod"}"# + "\n"
                + #"{"op":"capture.begin","id":"c_0193","sink":"deliver","pill":"command","context":["app","window","selection","url"]}"#)
        let hello = try harness.readMessage(client)
        XCTAssertEqual(hello["op"] as? String, "hello.ok")
        XCTAssertEqual(hello["phonon"] as? String, "9.9.9-test")
        let started = try harness.readMessage(client)
        XCTAssertEqual(started["op"] as? String, "capture.started")
        XCTAssertEqual(started["id"] as? String, "c_0193")
        XCTAssertEqual(harness.host.begun.first?.pill, .command)

        harness.coordinator.capturePartial(id: "c_0193", text: "turn the volume")
        let partial = try harness.readMessage(client)
        XCTAssertEqual(partial["op"] as? String, "partial")
        XCTAssertEqual(partial["seq"] as? Int, 1)

        // a second client is busy and does not disturb the first
        let other = try harness.connect()
        defer { close(other) }
        try harness.sendLine(other, #"{"op":"hello","v":1}"#)
        _ = try harness.readMessage(other)
        try harness.sendLine(
            other, #"{"op":"capture.begin","id":"x","sink":"deliver"}"#)
        XCTAssertEqual(try harness.readMessage(other)["code"] as? String, "busy")

        try harness.sendLine(client, #"{"op":"capture.end","id":"c_0193"}"#)
        harness.spin(until: { harness.host.ended == ["c_0193"] })
        harness.coordinator.captureFinished(
            id: "c_0193",
            CaptureFinal(
                text: "Turn the volume down a bit.", raw: "turn the volume down a bit",
                asrMs: 61, refineMs: 40, context: ["app": "com.google.Chrome"]))
        let final = try harness.readMessage(client)
        XCTAssertEqual(final["op"] as? String, "final")
        XCTAssertEqual(final["text"] as? String, "Turn the volume down a bit.")
        XCTAssertEqual(final["context"] as? [String: String], ["app": "com.google.Chrome"])
    }

    func testHangingUpCancelsTheOpenCapture() throws {
        let harness = try SocketHarness()
        defer { harness.stop() }
        let client = try harness.connect()
        try harness.sendLine(client, #"{"op":"hello","v":1}"#)
        _ = try harness.readMessage(client)
        try harness.sendLine(client, #"{"op":"capture.begin","id":"c1","sink":"deliver"}"#)
        _ = try harness.readMessage(client)
        close(client)
        harness.spin(until: { harness.host.cancelled == ["c1"] })
        XCTAssertEqual(harness.host.cancelled, ["c1"])
        XCTAssertFalse(harness.coordinator.isCapturing)
        harness.spin(until: { harness.server.clientCount == 0 })
        XCTAssertEqual(harness.server.clientCount, 0)
    }

    func testOverlongLineDropsTheClient() throws {
        let harness = try SocketHarness()
        defer { harness.stop() }
        let client = try harness.connect()
        defer { close(client) }
        let junk = String(repeating: "a", count: CaptureProtocol.maxLineBytes + 10)
        // Phonon may hang up before the whole line is written
        try? harness.sendLine(client, junk)
        XCTAssertEqual(try harness.readMessage(client)["code"] as? String, "line_too_long")
        XCTAssertTrue(harness.isClosed(client))
    }

    func testStreamsLevelOnlyWhileRecordingAndClampsRange() throws {
        let harness = try SocketHarness()
        defer { harness.stop() }
        let client = try harness.connect()
        defer { close(client) }
        try harness.sendLine(client, #"{"op":"hello","v":1,"client":"lapis.rs"}"#)
        _ = try harness.readMessage(client)
        try harness.sendLine(client, #"{"op":"capture.begin","id":"lvl1","sink":"deliver","pill":"command"}"#)
        XCTAssertEqual(try harness.readMessage(client)["op"] as? String, "capture.started")

        harness.coordinator.captureLevel(id: "lvl1", level: 0.4256)
        let m1 = try harness.readMessage(client)
        XCTAssertEqual(m1["op"] as? String, "level")
        XCTAssertEqual(m1["id"] as? String, "lvl1")
        XCTAssertEqual(m1["level"] as? Double ?? -1, 0.426, accuracy: 0.0001)

        harness.coordinator.captureLevel(id: "lvl1", level: 2.5)
        XCTAssertEqual(try harness.readMessage(client)["level"] as? Double ?? -1, 1.0, accuracy: 0.0001)

        harness.coordinator.captureLevel(id: "lvl1", level: -0.3)
        XCTAssertEqual(try harness.readMessage(client)["level"] as? Double ?? -1, 0.0, accuracy: 0.0001)

        try harness.sendLine(client, #"{"op":"capture.end","id":"lvl1"}"#)
        harness.spin(until: { harness.host.ended == ["lvl1"] })
        harness.coordinator.captureLevel(id: "lvl1", level: 0.8)
        harness.coordinator.captureFinished(
            id: "lvl1",
            CaptureFinal(text: "ok", raw: "ok", asrMs: 10, refineMs: 5, context: [:]))
        XCTAssertEqual(try harness.readMessage(client)["op"] as? String, "final")
    }

    func testBroadcastsNativeDictationOnlyToSubscribedClientsAndLapisRs() throws {
        let harness = try SocketHarness()
        defer { harness.stop() }
        let lapis = try harness.connect()
        defer { close(lapis) }
        let strict = try harness.connect()
        defer { close(strict) }

        try harness.sendLine(lapis, #"{"op":"hello","v":1,"client":"lapis.rs"}"#)
        XCTAssertEqual(try harness.readMessage(lapis)["op"] as? String, "hello.ok")
        try harness.sendLine(strict, #"{"op":"hello","v":1,"client":"studiod"}"#)
        XCTAssertEqual(try harness.readMessage(strict)["op"] as? String, "hello.ok")

        harness.coordinator.broadcastDictationState("idle")
        harness.coordinator.broadcastDictationState("listening")
        let s1 = try harness.readMessage(lapis)
        XCTAssertEqual(s1["op"] as? String, "dictation.state")
        XCTAssertEqual(s1["mode"] as? String, "listening")

        harness.coordinator.broadcastDictationLevel(0.6424)
        let lvl = try harness.readMessage(lapis)
        XCTAssertEqual(lvl["op"] as? String, "level")
        XCTAssertEqual(lvl["id"] as? String, "dictation")
        XCTAssertEqual(lvl["level"] as? Double ?? -1, 0.642, accuracy: 0.0001)

        harness.coordinator.broadcastDictationState("working")
        XCTAssertEqual(try harness.readMessage(lapis)["mode"] as? String, "working")
        harness.coordinator.broadcastDictationState("idle")
        XCTAssertEqual(try harness.readMessage(lapis)["mode"] as? String, "idle")

        // Strict client that did not opt in must not have received any unsolicited dictation frames
        try harness.sendLine(strict, #"{"op":"capture.begin","id":"s1","sink":"deliver"}"#)
        XCTAssertEqual(try harness.readMessage(strict)["op"] as? String, "capture.started")
        try harness.sendLine(strict, #"{"op":"capture.cancel","id":"s1"}"#)
        XCTAssertEqual(try harness.readMessage(strict)["op"] as? String, "cancelled")
    }

    func testPillSuppressionPolicyMatchesLapisRustOnly() {
        XCTAssertTrue(
            PillSuppressionPolicy.suppressesPill(
                bundleID: "dev.lapis.rust", bundleURL: URL(fileURLWithPath: "/Applications/lapis-rust.app")))
        XCTAssertTrue(
            PillSuppressionPolicy.suppressesPill(bundleID: "dev.lapis.rust", bundleURL: nil))
        XCTAssertTrue(
            PillSuppressionPolicy.suppressesPill(
                bundleID: nil, bundleURL: URL(fileURLWithPath: "/Applications/lapis-rust.app")))
        XCTAssertFalse(
            PillSuppressionPolicy.suppressesPill(
                bundleID: "dev.lapis.desktop", bundleURL: URL(fileURLWithPath: "/Applications/Lapis.app")))
        XCTAssertFalse(
            PillSuppressionPolicy.suppressesPill(
                bundleID: "com.apple.Safari", bundleURL: URL(fileURLWithPath: "/Applications/Safari.app")))
        XCTAssertFalse(PillSuppressionPolicy.suppressesPill(bundleID: nil, bundleURL: nil))
    }

    func testCancelAndDisconnectDuringProcessingCancelHostAndRequestDictationEnd() throws {
        // Explicit cancel after capture.end (while WAV writing / processing is in flight).
        let harness = try SocketHarness()
        defer { harness.stop() }
        let c1 = try harness.connect()
        defer { close(c1) }
        try harness.sendLine(c1, #"{"op":"hello","v":1,"client":"studiod"}"#)
        _ = try harness.readMessage(c1)
        try harness.sendLine(c1, #"{"op":"capture.begin","id":"wav1","sink":"deliver"}"#)
        XCTAssertEqual(try harness.readMessage(c1)["op"] as? String, "capture.started")
        try harness.sendLine(c1, #"{"op":"capture.end","id":"wav1"}"#)
        harness.spin(until: { harness.host.ended == ["wav1"] })
        try harness.sendLine(c1, #"{"op":"capture.cancel","id":"wav1"}"#)
        XCTAssertEqual(try harness.readMessage(c1)["op"] as? String, "cancelled")
        harness.spin(until: { harness.host.cancelled == ["wav1"] })
        XCTAssertEqual(harness.host.cancelled, ["wav1"])

        // Socket disconnect after capture.end (while WAV writing / processing is in flight).
        let c2 = try harness.connect()
        try harness.sendLine(c2, #"{"op":"hello","v":1,"client":"studiod"}"#)
        _ = try harness.readMessage(c2)
        try harness.sendLine(c2, #"{"op":"capture.begin","id":"wav2","sink":"deliver"}"#)
        XCTAssertEqual(try harness.readMessage(c2)["op"] as? String, "capture.started")
        try harness.sendLine(c2, #"{"op":"capture.end","id":"wav2"}"#)
        harness.spin(until: { harness.host.ended == ["wav1", "wav2"] })
        close(c2)
        harness.spin(until: { harness.host.cancelled == ["wav1", "wav2"] })
        XCTAssertEqual(harness.host.cancelled, ["wav1", "wav2"])

        // Policy emits dictation_end for the abandoned pass ID so Rust clears `finishing`.
        XCTAssertEqual(
            AppController.DeliveredAbandonPolicy.dictationEndID(
                processing: true, activeId: "p42", code: nil),
            "p42")
        XCTAssertEqual(
            AppController.DeliveredAbandonPolicy.dictationEndID(
                processing: true, activeId: "p42", code: "preempted"),
            "p42")
        XCTAssertNil(
            AppController.DeliveredAbandonPolicy.dictationEndID(
                processing: true, activeId: "p42", code: "engine_restart"))
        XCTAssertNil(
            AppController.DeliveredAbandonPolicy.dictationEndID(
                processing: false, activeId: "p42", code: nil))
    }
}
