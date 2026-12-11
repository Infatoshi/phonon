import Darwin
import Foundation
import Security

// The local capture socket (SPEC "Capture socket"): any process of the same user can ask
// Phonon for one voice capture whose text comes back over the socket instead of being
// pasted. Phonon records with its warm mic, transcribes and corrects with the same
// pipeline as a keyboard dictation, shows only the bottom capsule, and never types,
// pastes, writes the clipboard or activates anything for it (`sink: "deliver"`).
//
// Newline-delimited JSON, one object per line:
//   client: {"op":"hello","v":1,"client":"…"}
//           {"op":"capture.begin","id":"c1","sink":"deliver","pill":"command","context":["app","window","selection","url"]}
//           {"op":"capture.end","id":"c1"}   {"op":"capture.cancel","id":"c1"}
//   phonon: {"op":"hello.ok","v":1,"phonon":"1.6.0"}
//           {"op":"capture.started","id":"c1","mic_ms":38}
//           {"op":"level","id":"c1","level":0.42}
//           {"op":"dictation.state","mode":"listening"}
//           {"op":"partial","id":"c1","seq":1,"text":"turn the volume"}
//           {"op":"final","id":"c1","text":"…","raw":"…","asr_ms":61,"refine_ms":40,"context":{…}}
//           {"op":"cancelled","id":"c1"}   {"op":"error","id":"c1","code":"busy"}

// MARK: - Protocol

/// What a client may ask to know about where the user was when the capture began.
/// A field the privacy policy denies is left out of `final.context`, never faked.
enum CaptureContextField: String, CaseIterable, Sendable {
    case app
    case window
    case selection
    case url
}

/// The capsule's look for a delivered capture: `command` adds an amber tint, so a
/// capture that will be routed reads differently from one that will be pasted.
enum CapturePill: String, Sendable {
    case dictation
    case command
}

struct CaptureBegin: Equatable {
    let id: String
    let pill: CapturePill
    let context: [CaptureContextField]
}

enum CaptureRequest: Equatable {
    case hello(version: Int?, client: String, events: Set<String> = [])
    case begin(CaptureBegin, sink: String)
    case end(id: String)
    case cancel(id: String)
}

/// The text a delivered capture ends with.
struct CaptureFinal: Equatable {
    var text: String
    var raw: String
    var asrMs: Int
    var refineMs: Int
    var context: [String: String]
}

enum CaptureProtocol {
    static let version = 1
    /// One request line, bytes. A longer line is a broken or hostile client.
    static let maxLineBytes = 64 * 1024
    /// The only sink a socket client may ask for: the text comes back, nothing is pasted.
    static let deliverSink = "deliver"

    struct ParseError: Error, Equatable {
        let code: String
        let id: String?
    }

    static func parse(_ line: Data) -> Result<CaptureRequest, ParseError> {
        guard let object = try? JSONSerialization.jsonObject(with: line),
            let json = object as? [String: Any]
        else { return .failure(ParseError(code: "bad_json", id: nil)) }
        let id = json["id"] as? String
        guard let op = json["op"] as? String else {
            return .failure(ParseError(code: "bad_request", id: id))
        }
        switch op {
        case "hello":
            let events = Set((json["events"] as? [String]) ?? [])
            return .success(
                .hello(
                    version: json["v"] as? Int,
                    client: json["client"] as? String ?? "",
                    events: events))
        case "capture.begin", "capture.end", "capture.cancel":
            guard let id, !id.isEmpty else {
                return .failure(ParseError(code: "bad_request", id: nil))
            }
            if op == "capture.end" { return .success(.end(id: id)) }
            if op == "capture.cancel" { return .success(.cancel(id: id)) }
            let pill: CapturePill
            if let raw = json["pill"] as? String {
                guard let parsed = CapturePill(rawValue: raw) else {
                    return .failure(ParseError(code: "bad_request", id: id))
                }
                pill = parsed
            } else {
                pill = .dictation
            }
            // Unknown context names are skipped, so a newer client still works.
            var fields: [CaptureContextField] = []
            for name in json["context"] as? [String] ?? [] {
                if let field = CaptureContextField(rawValue: name), !fields.contains(field) {
                    fields.append(field)
                }
            }
            return .success(
                .begin(
                    CaptureBegin(id: id, pill: pill, context: fields),
                    sink: json["sink"] as? String ?? ""))
        default:
            return .failure(ParseError(code: "unknown_op", id: id))
        }
    }

    /// One message as one line: compact JSON (which escapes any newline inside a string)
    /// plus "\n".
    static func encode(_ message: [String: Any]) -> Data {
        var data =
            (try? JSONSerialization.data(
                withJSONObject: message, options: [.sortedKeys, .withoutEscapingSlashes]))
            ?? Data(#"{"op":"error","code":"internal"}"#.utf8)
        data.append(0x0A)
        return data
    }

    static func helloOK(phonon: String) -> [String: Any] {
        ["op": "hello.ok", "v": version, "phonon": phonon]
    }

    static func started(id: String, micMs: Int) -> [String: Any] {
        ["op": "capture.started", "id": id, "mic_ms": micMs]
    }

    static func level(id: String, level: Double) -> [String: Any] {
        let clamped = min(max(level.isFinite ? level : 0, 0), 1)
        let rounded = (clamped * 1000).rounded() / 1000
        return ["op": "level", "id": id, "level": rounded]
    }

    static func dictationState(mode: String) -> [String: Any] {
        ["op": "dictation.state", "mode": mode]
    }

    static func partial(id: String, seq: Int, text: String) -> [String: Any] {
        ["op": "partial", "id": id, "seq": seq, "text": text]
    }

    static func final(id: String, _ result: CaptureFinal) -> [String: Any] {
        [
            "op": "final", "id": id, "text": result.text, "raw": result.raw,
            "asr_ms": result.asrMs, "refine_ms": result.refineMs, "context": result.context,
        ]
    }

    static func cancelled(id: String) -> [String: Any] {
        ["op": "cancelled", "id": id]
    }

    static func error(id: String?, code: String) -> [String: Any] {
        var message: [String: Any] = ["op": "error", "code": code]
        if let id { message["id"] = id }
        return message
    }
}

/// Splits a byte stream into lines. A trailing "\r" is dropped and blank lines are
/// skipped; a line longer than the limit (with or without its newline yet) overflows.
struct LineFramer {
    let maxLineBytes: Int
    private var buffer = Data()

    init(maxLineBytes: Int = CaptureProtocol.maxLineBytes) {
        self.maxLineBytes = maxLineBytes
    }

    /// The complete lines `data` finishes, or nil once a line is over the limit.
    mutating func append(_ data: Data) -> [Data]? {
        buffer.append(data)
        var lines: [Data] = []
        while let newline = buffer.firstIndex(of: 0x0A) {
            var line = buffer[buffer.startIndex..<newline]
            buffer = Data(buffer[buffer.index(after: newline)...])
            guard line.count <= maxLineBytes else { return nil }
            if line.last == 0x0D { line = line.dropLast() }
            if !line.isEmpty { lines.append(Data(line)) }
        }
        guard buffer.count <= maxLineBytes else { return nil }
        return lines
    }
}

// MARK: - State machine

enum CaptureFailure: String, Error {
    /// A keyboard dictation is recording or still being corrected.
    case busy
    /// The microphone could not start.
    case mic
}

/// What the app does for a delivered capture. Phonon's `AppController` implements it
/// on the main actor; tests use a fake.
@MainActor
protocol CaptureHost: AnyObject {
    var phononVersion: String { get }
    /// A keyboard dictation is recording or still being corrected and inserted.
    var keyboardDictationActive: Bool { get }
    /// Start recording; the microphone start time in ms, or why it could not start.
    func beginDeliveredCapture(_ request: CaptureBegin) -> Result<Int, CaptureFailure>
    /// Stop recording; the host later calls `captureFinished` or `captureFailed`.
    func endDeliveredCapture(id: String)
    /// Drop the capture: no text, no paste, the capsule goes back to idle.
    func cancelDeliveredCapture(id: String)
}

/// The socket protocol's state: which client said hello, and the one capture open at a
/// time. Two captures never merge: a second begin while one is open is `busy`.
@MainActor
final class CaptureCoordinator {
    typealias ClientID = Int

    enum Phase: Equatable {
        case recording
        case finishing
    }

    struct Active: Equatable {
        let client: ClientID
        let id: String
        var phase: Phase
        var seq: Int
    }

    weak var host: CaptureHost?
    /// Sends one message to one client (the socket server's `send`).
    var send: (ClientID, [String: Any]) -> Void
    private var greeted: Set<ClientID> = []
    private var dictationSubscribers: Set<ClientID> = []
    private(set) var active: Active?
    private var lastBroadcastDictationMode = "idle"

    init(host: CaptureHost?, send: @escaping (ClientID, [String: Any]) -> Void) {
        self.host = host
        self.send = send
    }

    var isCapturing: Bool { active != nil }

    func receive(_ line: Data, from client: ClientID) {
        switch CaptureProtocol.parse(line) {
        case .failure(let error):
            send(client, CaptureProtocol.error(id: error.id, code: error.code))
        case .success(let request):
            handle(request, from: client)
        }
    }

    func handle(_ request: CaptureRequest, from client: ClientID) {
        switch request {
        case .hello(let version, let name, let events):
            guard version == CaptureProtocol.version else {
                send(client, CaptureProtocol.error(id: nil, code: "version"))
                return
            }
            greeted.insert(client)
            if events.contains("dictation") || name == "lapis.rs" {
                dictationSubscribers.insert(client)
            } else {
                dictationSubscribers.remove(client)
            }
            NSLog("phonon capture: hello from client \(client) (\(name.isEmpty ? "unnamed" : name))")
            send(client, CaptureProtocol.helloOK(phonon: host?.phononVersion ?? "dev"))
            if active == nil, dictationSubscribers.contains(client), lastBroadcastDictationMode != "idle" {
                send(client, CaptureProtocol.dictationState(mode: lastBroadcastDictationMode))
            }
        case .begin(let begin, let sink):
            guard greeted.contains(client) else {
                send(client, CaptureProtocol.error(id: begin.id, code: "hello_required"))
                return
            }
            guard sink == CaptureProtocol.deliverSink else {
                send(client, CaptureProtocol.error(id: begin.id, code: "unsupported_sink"))
                return
            }
            guard let host else {
                send(client, CaptureProtocol.error(id: begin.id, code: "unavailable"))
                return
            }
            guard active == nil, !host.keyboardDictationActive else {
                send(client, CaptureProtocol.error(id: begin.id, code: "busy"))
                return
            }
            // Open before the host starts, so anything it reports belongs to this capture.
            active = Active(client: client, id: begin.id, phase: .recording, seq: 0)
            switch host.beginDeliveredCapture(begin) {
            case .success(let micMs):
                send(client, CaptureProtocol.started(id: begin.id, micMs: micMs))
            case .failure(let failure):
                active = nil
                send(client, CaptureProtocol.error(id: begin.id, code: failure.rawValue))
            }
        case .end(let id):
            guard var current = active, current.client == client, current.id == id,
                current.phase == .recording
            else {
                send(client, CaptureProtocol.error(id: id, code: "unknown_id"))
                return
            }
            current.phase = .finishing
            active = current
            host?.endDeliveredCapture(id: id)
        case .cancel(let id):
            guard let current = active, current.client == client, current.id == id else {
                send(client, CaptureProtocol.error(id: id, code: "unknown_id"))
                return
            }
            active = nil
            host?.cancelDeliveredCapture(id: id)
            send(client, CaptureProtocol.cancelled(id: id))
        }
    }

    /// A client hung up: its open capture is cancelled, never finished.
    func clientDisconnected(_ client: ClientID) {
        greeted.remove(client)
        dictationSubscribers.remove(client)
        guard let current = active, current.client == client else { return }
        active = nil
        host?.cancelDeliveredCapture(id: current.id)
    }

    // From the host.

    func captureLevel(id: String, level: Double) {
        guard let current = active, current.id == id, current.phase == .recording else { return }
        send(current.client, CaptureProtocol.level(id: id, level: level))
    }

    /// Broadcasts native Fn dictation mic RMS energy to opted-in clients (or `lapis.rs`)
    /// while no delivered socket capture is active.
    func broadcastDictationLevel(_ level: Double) {
        guard active == nil, !dictationSubscribers.isEmpty else { return }
        let message = CaptureProtocol.level(id: "dictation", level: level)
        for client in dictationSubscribers.sorted() {
            send(client, message)
        }
    }

    /// Broadcasts native Fn dictation state transitions ("listening" | "working" | "idle")
    /// to opted-in clients (or `lapis.rs`) while no delivered socket capture is active.
    func broadcastDictationState(_ mode: String) {
        guard active == nil else { return }
        guard mode != lastBroadcastDictationMode else { return }
        lastBroadcastDictationMode = mode
        guard !dictationSubscribers.isEmpty else { return }
        let message = CaptureProtocol.dictationState(mode: mode)
        for client in dictationSubscribers.sorted() {
            send(client, message)
        }
    }

    func capturePartial(id: String, text: String) {
        guard var current = active, current.id == id, !text.isEmpty else { return }
        current.seq += 1
        active = current
        send(current.client, CaptureProtocol.partial(id: id, seq: current.seq, text: text))
    }

    func captureFinished(id: String, _ result: CaptureFinal) {
        guard let current = active, current.id == id else { return }
        active = nil
        send(current.client, CaptureProtocol.final(id: id, result))
    }

    func captureFailed(id: String, code: String) {
        guard let current = active, current.id == id else { return }
        active = nil
        send(current.client, CaptureProtocol.error(id: id, code: code))
    }
}

// MARK: - Paste guard

/// Set while a delivered capture is open: `Typer.emit` refuses to touch the clipboard or
/// post Command-V, so no code path can paste a capture a client asked to have delivered.
@MainActor
enum PasteGuard {
    static var deliveredCaptureActive = false
}

// MARK: - Socket server

/// The Unix domain socket: mode 0600, same-user peers only (`getpeereid`), one
/// long-lived connection per client. Everything runs on the main queue.
@MainActor
final class CaptureSocketServer {
    typealias ClientID = CaptureCoordinator.ClientID

    enum StartError: Error, CustomStringConvertible {
        case pathTooLong(String)
        case notASocket(String)
        case system(String, Int32)

        var description: String {
            switch self {
            case .pathTooLong(let path): return "socket path too long: \(path)"
            case .notASocket(let path): return "not a socket, left in place: \(path)"
            case .system(let call, let code): return "\(call): \(String(cString: strerror(code)))"
            }
        }
    }

    /// Bytes waiting for a client that does not read; past this it is dropped.
    static let maxPendingOutput = 1 << 20

    nonisolated static func defaultPath() -> String {
        PhononDataPaths.supportDirectory().appendingPathComponent("capture.sock").path
    }

    private final class Client {
        let fd: Int32
        var framer = LineFramer()
        var readSource: DispatchSourceRead?
        var writeSource: DispatchSourceWrite?
        var pending = Data()

        init(fd: Int32) { self.fd = fd }
    }

    let path: String
    var onLine: (ClientID, Data) -> Void = { _, _ in }
    var onDisconnect: (ClientID) -> Void = { _ in }
    private var listenFD: Int32 = -1
    private var acceptSource: DispatchSourceRead?
    private var clients: [ClientID: Client] = [:]
    private var nextClient: ClientID = 1

    init(path: String = CaptureSocketServer.defaultPath()) {
        self.path = path
    }

    /// The socket at `path`, listening, with its lines going to a coordinator for `host`.
    static func serve(host: CaptureHost, path: String = defaultPath()) throws -> (
        CaptureSocketServer, CaptureCoordinator
    ) {
        let server = CaptureSocketServer(path: path)
        let coordinator = CaptureCoordinator(host: host) { [weak server] client, message in
            server?.send(message, to: client)
        }
        server.onLine = { [weak coordinator] client, line in
            coordinator?.receive(line, from: client)
        }
        server.onDisconnect = { [weak coordinator] client in
            coordinator?.clientDisconnected(client)
        }
        try server.start()
        return (server, coordinator)
    }

    var clientCount: Int { clients.count }

    func start() throws {
        guard listenFD < 0 else { return }
        let directory = (path as NSString).deletingLastPathComponent
        try? FileManager.default.createDirectory(
            atPath: directory, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        try removeStaleSocket()

        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let capacity = MemoryLayout.size(ofValue: address.sun_path)
        let bytes = Array(path.utf8)
        guard bytes.count < capacity else { throw StartError.pathTooLong(path) }
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.copyBytes(from: bytes)
            raw[bytes.count] = 0
        }
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)

        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw StartError.system("socket", errno) }
        Self.configure(fd)
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard bound == 0 else {
            let code = errno
            close(fd)
            throw StartError.system("bind", code)
        }
        // Owner only; the peer uid check below covers the instant before this.
        guard chmod(path, 0o600) == 0, listen(fd, 8) == 0 else {
            let code = errno
            close(fd)
            unlink(path)
            throw StartError.system("listen", code)
        }
        listenFD = fd
        let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: .main)
        source.setEventHandler { [weak self] in
            MainActor.assumeIsolated { self?.acceptClients() }
        }
        source.setCancelHandler { close(fd) }
        acceptSource = source
        source.resume()
        NSLog("phonon capture: listening on \(path)")
    }

    func stop() {
        for id in Array(clients.keys) { drop(id, notify: false) }
        acceptSource?.cancel()
        acceptSource = nil
        if listenFD >= 0 {
            listenFD = -1
            unlink(path)
        }
    }

    func send(_ message: [String: Any], to id: ClientID) {
        guard let client = clients[id] else { return }
        client.pending.append(CaptureProtocol.encode(message))
        flush(id)
    }

    /// A socket left by an earlier run is removed; anything else at the path is not.
    private func removeStaleSocket() throws {
        var info = stat()
        guard lstat(path, &info) == 0 else { return }
        guard (info.st_mode & S_IFMT) == S_IFSOCK else { throw StartError.notASocket(path) }
        guard unlink(path) == 0 else { throw StartError.system("unlink", errno) }
    }

    /// Non-blocking, closed in the engine and any other child, no SIGPIPE on a write to
    /// a client that hung up.
    private static func configure(_ fd: Int32) {
        _ = fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
        var on: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
    }

    private func acceptClients() {
        while true {
            let fd = accept(listenFD, nil, nil)
            guard fd >= 0 else { return }
            Self.configure(fd)
            var uid: uid_t = 0
            var gid: gid_t = 0
            guard getpeereid(fd, &uid, &gid) == 0, uid == geteuid() else {
                NSLog("phonon capture: refused a peer of another user (uid \(uid))")
                close(fd)
                continue
            }
            let id = nextClient
            nextClient += 1
            NSLog("phonon capture: client \(id) connected: \(Self.peerIdentity(fd))")
            let client = Client(fd: fd)
            let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: .main)
            source.setEventHandler { [weak self] in
                MainActor.assumeIsolated { self?.readClient(id) }
            }
            source.setCancelHandler { close(fd) }
            client.readSource = source
            clients[id] = client
            source.resume()
        }
    }

    private func readClient(_ id: ClientID) {
        guard let client = clients[id] else { return }
        var chunk = [UInt8](repeating: 0, count: 16 * 1024)
        while true {
            let count = chunk.withUnsafeMutableBytes { read(client.fd, $0.baseAddress, $0.count) }
            if count > 0 {
                guard let lines = client.framer.append(Data(chunk[0..<count])) else {
                    send(CaptureProtocol.error(id: nil, code: "line_too_long"), to: id)
                    drop(id, notify: true)
                    return
                }
                for line in lines {
                    onLine(id, line)
                    // the handler may have dropped this client
                    guard clients[id] != nil else { return }
                }
            } else if count == 0 || (errno != EAGAIN && errno != EINTR) {
                drop(id, notify: true)
                return
            } else if errno == EAGAIN {
                return
            }
        }
    }

    private func flush(_ id: ClientID) {
        guard let client = clients[id] else { return }
        while !client.pending.isEmpty {
            let written = client.pending.withUnsafeBytes {
                write(client.fd, $0.baseAddress, $0.count)
            }
            if written > 0 {
                client.pending.removeFirst(written)
            } else if written < 0 && errno == EINTR {
                continue
            } else if written < 0 && errno == EAGAIN {
                break
            } else {
                drop(id, notify: true)
                return
            }
        }
        if client.pending.isEmpty {
            client.writeSource?.cancel()
            client.writeSource = nil
        } else if client.pending.count > Self.maxPendingOutput {
            NSLog("phonon capture: client \(id) stopped reading; dropping it")
            drop(id, notify: true)
        } else if client.writeSource == nil {
            let source = DispatchSource.makeWriteSource(fileDescriptor: client.fd, queue: .main)
            source.setEventHandler { [weak self] in
                MainActor.assumeIsolated { self?.flush(id) }
            }
            client.writeSource = source
            source.resume()
        }
    }

    private func drop(_ id: ClientID, notify: Bool) {
        guard let client = clients.removeValue(forKey: id) else { return }
        client.writeSource?.cancel()
        client.readSource?.cancel()  // its cancel handler closes the socket
        NSLog("phonon capture: client \(id) disconnected")
        if notify { onDisconnect(id) }
    }

    /// The peer's pid (`LOCAL_PEERPID`) and code-signing identifier, for the log only.
    private static func peerIdentity(_ fd: Int32) -> String {
        var pid: pid_t = 0
        var length = socklen_t(MemoryLayout<pid_t>.size)
        guard getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &length) == 0, pid > 0 else {
            return "pid unknown"
        }
        var code: SecCode?
        let attributes = [kSecGuestAttributePid: pid] as CFDictionary
        var staticCode: SecStaticCode?
        var info: CFDictionary?
        guard SecCodeCopyGuestWithAttributes(nil, attributes, [], &code) == errSecSuccess,
            let code, SecCodeCopyStaticCode(code, [], &staticCode) == errSecSuccess,
            let staticCode,
            SecCodeCopySigningInformation(
                staticCode, SecCSFlags(rawValue: kSecCSSigningInformation), &info)
                == errSecSuccess,
            let signing = info as? [String: Any]
        else { return "pid \(pid), unsigned or unreadable" }
        let identifier = signing[kSecCodeInfoIdentifier as String] as? String ?? "no identifier"
        let team = signing[kSecCodeInfoTeamIdentifier as String] as? String ?? "no team"
        return "pid \(pid), \(identifier) (team \(team))"
    }
}
