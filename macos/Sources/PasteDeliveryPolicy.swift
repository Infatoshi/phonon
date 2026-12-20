import Foundation

/// Delivery policies for pasting dictated text into coding-CLI terminals and Chromium browsers.
enum PasteDeliveryPolicy {
    enum CodingCLI: Equatable {
        case claude
        case codex
    }

    private static let terminalBundleIDs: Set<String> = [
        "com.apple.terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.warp-stable",
        "dev.warp.warp-preview",
        "net.kovidgoyal.kitty",
        "org.alacritty",
        "com.github.wez.wezterm",
        "co.zeit.hyper",
        "com.cmuxterm.app",
        "dev.lapis.desktop",
        "com.raphaelamorim.rio",
    ]

    private static let chromiumBundleIDs: Set<String> = [
        "com.google.chrome",
        "com.google.chrome.canary",
        "com.google.chrome.beta",
        "com.google.chrome.dev",
        "com.brave.browser",
        "com.brave.browser.beta",
        "com.brave.browser.nightly",
        "company.thebrowser.browser",
        "com.microsoft.edgemac",
        "org.chromium.chromium",
        "com.vivaldi.vivaldi",
    ]

    static func codingCLI(bundleID: String?, windowTitle: String?) -> CodingCLI? {
        guard let bundleID else { return nil }
        let loweredBundle = bundleID.lowercased()
        guard terminalBundleIDs.contains(loweredBundle) else { return nil }

        let loweredTitle = windowTitle?.lowercased() ?? ""
        if loweredTitle.contains("claude") {
            return .claude
        }
        if loweredTitle.contains("codex") {
            return .codex
        }
        // `cmux` hosts coding-agent TUIs (Claude Code / Codex) under workspace names
        // that rarely include "claude"/"codex" in the window title; use safe `.claude`
        // chunking (single chunk for <= 600 chars & <= 2 newlines, lossless chunked above).
        if loweredBundle == "com.cmuxterm.app" {
            return .claude
        }
        return nil
    }

    static func chunks(for text: String, cli: CodingCLI) -> [String] {
        guard !text.isEmpty else { return [text] }

        let maxChars: Int
        let maxNewlines: Int?
        switch cli {
        case .claude:
            maxChars = 600
            maxNewlines = 2
        case .codex:
            maxChars = 1000
            maxNewlines = nil
        }

        let totalNewlines = text.reduce(0) { count, ch in
            count + (isNewlineChar(ch) ? 1 : 0)
        }
        if text.count <= maxChars && (maxNewlines == nil || totalNewlines <= maxNewlines!) {
            return [text]
        }

        var result: [String] = []
        var start = text.startIndex

        while start < text.endIndex {
            var idx = start
            var chars = 0
            var newlines = 0
            var hitNewlineCap = false

            while idx < text.endIndex && chars < maxChars {
                let ch = text[idx]
                if isNewlineChar(ch) {
                    if let limit = maxNewlines, newlines + 1 > limit {
                        hitNewlineCap = true
                        break
                    }
                    newlines += 1
                }
                idx = text.index(after: idx)
                chars += 1
            }

            if idx == text.endIndex {
                result.append(String(text[start..<idx]))
                break
            }

            let splitIndex = bestSplitIndex(
                in: text,
                from: start,
                hardEnd: idx,
                maxChars: maxChars,
                preferNewline: hitNewlineCap
            )
            result.append(String(text[start..<splitIndex]))
            start = splitIndex
        }

        return result
    }

    static func usesChromePasteWorkaround(bundleID: String?) -> Bool {
        guard let bundleID else { return false }
        return chromiumBundleIDs.contains(bundleID.lowercased())
    }

    static func protectBoundarySpaces(_ text: String, before: String, after: String) -> String {
        guard !text.isEmpty else { return text }

        let nbsp = "\u{00A0}"
        var result = text

        if !before.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           result.hasPrefix(" ") {
            result = nbsp + result.dropFirst()
        }

        if !after.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           result.hasSuffix(" ") {
            result = result.dropLast() + nbsp
        }

        return result
    }

    private static func isNewlineChar(_ ch: Character) -> Bool {
        ch == "\n" || ch == "\r\n" || ch == "\r"
    }

    private static func bestSplitIndex(
        in text: String,
        from start: String.Index,
        hardEnd: String.Index,
        maxChars: Int,
        preferNewline: Bool
    ) -> String.Index {
        let minPreferredOffset = max(1, maxChars / 4)

        var lastNewlineAfter: String.Index?
        var lastPreferredNewlineAfter: String.Index?
        var lastSentenceAfter: String.Index?
        var lastWhitespaceAfter: String.Index?

        var cursor = start
        var offset = 0
        var prevChar: Character?

        while cursor < hardEnd {
            let ch = text[cursor]
            let next = text.index(after: cursor)
            offset += 1

            if isNewlineChar(ch) {
                lastNewlineAfter = next
                if offset >= minPreferredOffset {
                    lastPreferredNewlineAfter = next
                }
            }

            if ch.isWhitespace {
                lastWhitespaceAfter = next
                if let prev = prevChar, prev == "." || prev == "!" || prev == "?" {
                    if offset >= minPreferredOffset {
                        lastSentenceAfter = next
                    }
                }
            }

            prevChar = ch
            cursor = next
        }

        if preferNewline, let nl = lastNewlineAfter {
            return nl
        }
        if let nl = lastPreferredNewlineAfter {
            return nl
        }
        if let sent = lastSentenceAfter {
            return sent
        }
        if let nl = lastNewlineAfter {
            return nl
        }
        if let ws = lastWhitespaceAfter {
            return ws
        }
        return hardEnd
    }
}
