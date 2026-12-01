import Foundation

/// The refiner's pinned file and the policy for getting it onto the iPhone: the twin of Android's
/// `Models.REFINER` (Models.kt) and `NetworkGate` / `ensureWhenAllowed` (ModelStore.kt).
///
/// Stage 1 is the speech model (ParakeetModel, any network). Stage 2 is this 988 MB file, fetched lazily once the
/// speech model has settled, and only on a network that is neither expensive (cellular, personal hotspot) nor
/// constrained (Low Data Mode) unless the user taps once to allow mobile data (remembered in UserDefaults). It lands
/// at Documents/refiner.gguf, the path a developer sideload has always used, with ModelStore's resume (`.partial/`),
/// sha256 check and marker (`.verified/`), so a verified file is never rehashed at startup. Plain Foundation, so the
/// unit tests compile it.
enum RefinerModel {
    static let repo = "Infatoshi/phonon-refiner-1.7b"
    /// Clean-Room Light v2c Q4_K_S-e4 (stripped metadata), unified across all 4 platforms
    static let revision = "90e40ad29f234f3c3e8261e2af6acd9d126bf8d8"
    static let remoteName = "phonon-refiner-1.7b-Q4_K_S-e4.gguf"

    static let file = ModelFile(
        path: "refiner.gguf",
        url: URL(string: "https://huggingface.co/\(repo)/resolve/\(revision)/\(remoteName)")!,
        sha256: "8ef78f5f5d0a052a032034365a07e4045043c9a5adb7364c1404d1f9d938258a",
        size: 988_453_504)

    /// The automatic download is skipped below this much RAM (ProcessInfo.physicalMemory, MB): the iPhone SE 2nd
    /// generation (3 GB, A13 so RefinerSupport would allow it) reports about 2.8 GB, a 4 GB iPhone about 3.7 GB.
    /// Android's gate is MemTotal >= 4000 MB; iOS reports less of a 4 GB phone, hence the lower bar. A sideloaded
    /// file still loads whatever the RAM.
    static let minMemoryMB: UInt64 = 3_500

    static func wantsDownload(physicalMemory bytes: UInt64) -> Bool { bytes >> 20 >= minMemoryMB }

    /// The remembered one-tap override: download the refiner on mobile data too.
    static let cellularKey = "refinerOnCellular"

    static func cellularAllowed(_ defaults: UserDefaults = .standard) -> Bool { defaults.bool(forKey: cellularKey) }

    static func allowCellular(_ defaults: UserDefaults = .standard) { defaults.set(true, forKey: cellularKey) }

    /// What loadRefiner does with what is on disk.
    enum Plan: Equatable {
        /// the CPU cannot run the refiner (RefinerSupport): never load, never download
        case unsupported
        /// the pinned file, verified earlier (its marker matches): load it, no hashing
        case load
        /// a file of another size at Documents/refiner.gguf (a developer's sideload): load it as it is
        case loadSideloaded
        /// a file of the pinned size with no marker (copied in by hand, or an earlier build): hash it once
        case verify
        /// nothing there: download, if this iPhone has the RAM for it
        case download
        /// nothing there and too little RAM: stay on the dictionary-only path
        case skip
    }

    static func plan(supported: Bool, store: ModelStore, physicalMemory: UInt64,
                     file: ModelFile = RefinerModel.file) -> Plan {
        guard supported else { return .unsupported }
        if store.isReady(file) { return .load }
        let attrs = try? FileManager.default.attributesOfItem(atPath: store.file(file).path)
        if let size = (attrs?[.size] as? NSNumber)?.int64Value {
            return size == file.size ? .verify : .loadSideloaded
        }
        return wantsDownload(physicalMemory: physicalMemory) ? .download : .skip
    }
}

/// Whether a large download may use the current network: an unmetered one, or any network once the user has
/// allowed mobile data. The app feeds `setUnmetered` from NWPathMonitor (`unmetered(...)` below); the tests drive
/// it by hand. Swift twin of Android's NetworkGate.
final class NetworkGate: @unchecked Sendable {
    private let lock = NSLock()
    private var unmetered: Bool
    private var cellularAllowed: Bool
    private var waiters: [UUID: CheckedContinuation<Void, Never>] = [:]

    init(unmetered: Bool = false, cellularAllowed: Bool = false) {
        self.unmetered = unmetered
        self.cellularAllowed = cellularAllowed
    }

    /// An NWPath's verdict: satisfied, not expensive (cellular, hotspot), not constrained (Low Data Mode).
    static func unmetered(satisfied: Bool, isExpensive: Bool, isConstrained: Bool) -> Bool {
        satisfied && !isExpensive && !isConstrained
    }

    var allowed: Bool { lock.withLock { unmetered || cellularAllowed } }

    func setUnmetered(_ value: Bool) { update { unmetered = value } }

    func allowCellular() { update { cellularAllowed = true } }

    private func update(_ change: () -> Void) {
        let woken: [CheckedContinuation<Void, Never>] = lock.withLock {
            change()
            guard unmetered || cellularAllowed else { return [] }
            defer { waiters.removeAll() }
            return Array(waiters.values)
        }
        woken.forEach { $0.resume() }
    }

    /// Returns once `allowed` (at once if it already is), or when the task is cancelled.
    func awaitAllowed() async {
        let id = UUID()
        await withTaskCancellationHandler {
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                let now: Bool = lock.withLock {
                    if unmetered || cellularAllowed || Task.isCancelled { return true }
                    waiters[id] = c
                    return false
                }
                if now { c.resume() }
            }
        } onCancel: {
            let c = lock.withLock { waiters.removeValue(forKey: id) }
            c?.resume()
        }
    }
}

extension ModelStore {
    /// `ensure` that only transfers while `gate` allows: it waits for the gate first (calling `onWaiting`), and a
    /// download paused because the network turned metered resumes from its part once the gate opens again. A file
    /// whose part is already complete needs no network (hashing and the rename are local).
    func ensureWhenAllowed(_ files: [ModelFile], gate: NetworkGate,
                           onWaiting: @escaping @Sendable () -> Void = {},
                           onAllowed: @escaping @Sendable () -> Void = {},
                           progress: @escaping @Sendable (Int64, Int64) -> Void = { _, _ in }) async throws {
        while true {
            try Task.checkCancellation()
            if !gate.allowed && remaining(files) > 0 {
                onWaiting()
                await gate.awaitAllowed()
                try Task.checkCancellation()
                onAllowed()
            }
            do {
                try await ensure(files, allowed: { gate.allowed }, progress: progress)
                return
            } catch is ModelStore.Paused {
                continue
            }
        }
    }
}
