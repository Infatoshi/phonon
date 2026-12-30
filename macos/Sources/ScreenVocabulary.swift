import ApplicationServices
import Foundation
import os

/// Temporary per-dictation vocabulary read from the focused window's accessibility text at
/// key-down: product names, acronyms, identifiers and proper nouns on screen, sent to the
/// engine as `screen_terms` so the recognizer and the correction can spell them. Unlike
/// screen OCR (Screen Recording, `screen_context`) this needs only Accessibility, and only
/// the extracted terms ever leave this file, never the window text.

/// Structured vocabulary harvested from window text (AX or Vision OCR).
struct ExtractedVocabulary: Equatable {
    let terms: [String]
    let variableNames: [String]
    let repoFiles: [String]

    static let empty = ExtractedVocabulary(terms: [], variableNames: [], repoFiles: [])
}

/// Pure term extraction from window text.
enum ScreenVocabularyExtractor {
    static let defaultMaxTerms = 64
    static let maxTokenLength = 32
    static let maxBigramLength = 40
    static let maxStructuredPerKind = 32

    /// File extensions preserved on dot-separated tokens (`pa.metal`, `pe.mm`, `Cargo.toml`).
    static let codeFileExtensions: Set<String> = [
        "py", "rs", "swift", "mm", "m", "metal", "cu", "cuh", "c", "cc", "cpp", "h", "hpp",
        "ts", "tsx", "js", "jsx", "mjs", "cjs", "json", "toml", "yaml", "yml", "md", "sh",
        "zsh", "bash", "sql", "css", "html", "go", "java", "kt", "rb", "txt", "cfg", "ini",
        "lock", "gguf", "onnx", "safetensors", "plist", "cmake", "env", "conf",
    ]

    /// Known dotfiles preserved even without a stem before the dot (`.zshrc`, `.gitignore`).
    static let knownDotfiles: Set<String> = [
        ".zshrc", ".bashrc", ".bash_profile", ".zprofile", ".profile", ".env", ".envrc",
        ".gitignore", ".gitattributes", ".gitmodules", ".gitconfig", ".editorconfig",
        ".prettierrc", ".eslintrc", ".npmrc", ".vimrc", ".tmux.conf", ".cargo",
    ]

    /// Common sentence-opening or function words that never start or end a proper-noun bigram.
    static let bigramStopwords: Set<String> = [
        "the", "a", "an", "this", "that", "these", "those", "with", "from", "into", "onto",
        "when", "where", "what", "which", "who", "whom", "whose", "why", "how", "then", "they",
        "them", "their", "there", "here", "after", "before", "about", "above", "below", "under",
        "over", "between", "through", "during", "without", "within", "against", "some", "many",
        "most", "more", "less", "each", "every", "both", "such", "also", "just", "only", "even",
        "still", "very", "much", "well", "your", "our", "his", "her", "its", "please", "thank",
        "thanks", "hello", "hey", "next", "last", "first", "second", "third", "today",
        "yesterday", "tomorrow", "maybe", "sure", "another", "other", "however", "therefore",
        "because", "while", "since", "although", "though", "unless", "until", "using", "based",
        "make", "check", "verify", "compare", "see", "run", "move", "open", "close", "click",
        "press", "type", "enter", "select", "copy", "paste", "delete", "edit", "view", "file",
        "window", "help", "search", "settings", "recent", "sidebar", "status", "details",
        "summary", "preview", "history", "active", "running", "ready", "working", "agent",
    ]

    /// UI chrome and log labels that are on nearly every screen and are never what was said.
    static let stoplist: Set<String> = [
        "recent", "sidebar", "settings", "search", "home", "file", "files", "edit", "view",
        "window", "windows", "help", "new", "open", "save", "close", "share", "more", "today",
        "info", "debug", "error", "warn", "todo", "fixme", "note", "trace",
        // Status, deck, chat and editor chrome (e.g. Lapis, Slack, Chrome, terminals).
        "quiet", "connected", "disconnected", "target", "drafter", "output", "input", "working",
        "tldr", "top", "find", "back", "push", "all", "personal", "ready", "idle", "status",
        "details", "summary", "preview", "history", "messages", "terminal", "console", "actions",
        "options", "profile", "account", "general", "advanced", "default", "auto", "manual",
        "none", "done", "cancel", "submit", "send", "copy", "paste", "delete", "clear", "refresh",
        "loading", "waiting", "thinking", "next", "previous", "hide", "show", "start", "stop",
        "run", "build", "test", "check", "folder", "folders", "tab", "tabs", "panel", "running",
        "active", "menu", "overview", "you", "high", "low", "medium", "fast", "slow", "enable",
        "enabled", "disable", "disabled", "off", "on", "yes", "no", "ok", "okay", "add", "remove",
        "create", "update", "reset", "retry", "continue", "skip", "dismiss", "accept", "reject",
        "allow", "deny", "mute", "unmute", "pin", "unpin", "expand", "collapse", "filter", "sort",
        "export", "import", "download", "upload", "sync", "synced", "offline", "online", "unread",
        "pinned", "draft", "drafts", "inbox", "sent", "archive", "trash", "spam", "reply",
        "forward", "thread", "threads", "channel", "channels", "direct", "workspace", "project",
        "projects", "branch", "commit", "diff", "logs", "prompt", "response", "session",
        "sessions",
    ]

    /// Suffixes that make a leading number a measurement (`100ms`, `1080p`, `16gb`).
    static let unitSuffixes: Set<String> = [
        "ns", "us", "µs", "ms", "s", "sec", "secs", "min", "mins", "h", "hr", "hrs", "d",
        "day", "days", "wk", "mo", "yr", "yrs", "p", "i", "x", "k", "m", "b", "t", "kb", "mb",
        "gb", "tb", "pb", "kib", "mib", "gib", "tib", "bit", "bits", "bps", "kbps", "mbps",
        "gbps", "hz", "khz", "mhz", "ghz", "fps", "px", "pt", "em", "rem", "dpi", "ppi", "w",
        "kw", "v", "mv", "a", "ma", "mah", "wh", "kwh", "mm", "cm", "km", "in", "ft", "mi",
        "g", "kg", "mg", "lb", "lbs", "oz", "c", "f", "l", "ml", "tok", "toks", "tokens", "pct",
        "db", "gbs", "tflops", "gflops", "flops", "op", "ops",
    ]

    /// Common English hyphen compounds that look like identifiers but never are.
    static let hyphenStoplist: Set<String> = [
        "e-mail", "built-in", "real-time", "so-called", "long-term", "short-term", "well-known",
        "up-to-date", "follow-up", "sign-in", "sign-up", "log-in", "opt-in", "opt-out",
        "add-on", "check-in", "one-time", "full-screen", "drag-and-drop", "read-only",
        "high-quality", "low-latency", "end-to-end", "self-hosted", "open-source",
    ]

    private struct Token {
        let text: String
        let sentenceStart: Bool
        let lineIndex: Int
        let adjacentToPrev: Bool
        let isFile: Bool
        let isFlag: Bool
    }

    /// Terms on screen worth teaching the recognizer, most frequent first (ties: first
    /// seen), at most `maxTerms`. `known`: terms already in the dictionary (any case).
    static func extract(
        from text: String, known: Set<String> = [], maxTerms: Int = defaultMaxTerms
    ) -> [String] {
        extractStructured(from: text, windowTitle: nil, known: known, maxTerms: maxTerms).terms
    }

    /// Structured extraction from OCR/AX window text + optional window title:
    /// returns ranked `terms` (including proper-noun bigrams, filenames, flags, identifiers),
    /// plus separate `variableNames` and `repoFiles` for refiner entity grounding.
    /// For multi-line windows (>= 12 lines), bottom/active lines near the prompt/cursor get
    /// a recency boost over top window chrome and stale scrollback.
    static func extractStructured(
        from text: String,
        windowTitle: String? = nil,
        known: Set<String> = [],
        maxTerms: Int = defaultMaxTerms
    ) -> ExtractedVocabulary {
        guard maxTerms > 0 else { return .empty }
        let combined: String
        if let title = windowTitle?.trimmingCharacters(in: .whitespacesAndNewlines), !title.isEmpty {
            combined = text.isEmpty ? title : "\(text)\n\(title)"
        } else {
            combined = text
        }
        guard !combined.isEmpty else { return .empty }

        let knownLower = Set(known.map { $0.lowercased() })
        let tokens = tokenize(combined)
        let totalLines = (tokens.last?.lineIndex ?? 0) + 1
        let useRecencyBoost = totalLines >= 12
        let midLineStart = max(0, totalLines / 2)
        let bottomLineStart = max(0, (totalLines * 80) / 100)

        var scores: [String: Int] = [:]
        var firstIndex: [String: Int] = [:]
        var lastLine: [String: Int] = [:]
        var form: [String: String] = [:]
        var order = 0

        var varScores: [String: Int] = [:]
        var varFirst: [String: Int] = [:]
        var varLastLine: [String: Int] = [:]
        var varForm: [String: String] = [:]
        var fileScores: [String: Int] = [:]
        var fileFirst: [String: Int] = [:]
        var fileLastLine: [String: Int] = [:]
        var fileForm: [String: String] = [:]

        func record(
            _ term: String, weight: Int, line: Int,
            to scoreMap: inout [String: Int],
            firstMap: inout [String: Int],
            lastLineMap: inout [String: Int],
            formMap: inout [String: String],
            checkKnown: Bool
        ) {
            let key = term.lowercased()
            if checkKnown && knownLower.contains(key) { return }
            scoreMap[key, default: 0] += weight
            lastLineMap[key] = max(lastLineMap[key] ?? -1, line)
            if firstMap[key] == nil {
                firstMap[key] = order
                formMap[key] = term
                order += 1
            }
        }

        for idx in tokens.indices {
            let token = tokens[idx]
            let weight: Int
            if !useRecencyBoost {
                weight = 1
            } else if token.lineIndex >= bottomLineStart {
                weight = 4
            } else if token.lineIndex >= midLineStart {
                weight = 2
            } else {
                weight = 1
            }

            if token.isFile {
                let fileName = token.text
                if fileName.count <= maxBigramLength {
                    record(
                        fileName, weight: weight, line: token.lineIndex,
                        to: &scores, firstMap: &firstIndex, lastLineMap: &lastLine, formMap: &form,
                        checkKnown: true)
                    record(
                        fileName, weight: weight, line: token.lineIndex,
                        to: &fileScores, firstMap: &fileFirst, lastLineMap: &fileLastLine,
                        formMap: &fileForm, checkKnown: false)
                }
                continue
            }

            if token.isFlag {
                if token.text.count <= maxTokenLength {
                    record(
                        token.text, weight: weight, line: token.lineIndex,
                        to: &scores, firstMap: &firstIndex, lastLineMap: &lastLine, formMap: &form,
                        checkKnown: true)
                    record(
                        token.text, weight: weight, line: token.lineIndex,
                        to: &varScores, firstMap: &varFirst, lastLineMap: &varLastLine,
                        formMap: &varForm, checkKnown: false)
                }
                continue
            }

            if let term = keep(token.text, sentenceStart: token.sentenceStart) {
                record(
                    term, weight: weight, line: token.lineIndex,
                    to: &scores, firstMap: &firstIndex, lastLineMap: &lastLine, formMap: &form,
                    checkKnown: true)
                if isCodeVariableIdentifier(term) {
                    record(
                        term, weight: weight, line: token.lineIndex,
                        to: &varScores, firstMap: &varFirst, lastLineMap: &varLastLine,
                        formMap: &varForm, checkKnown: false)
                }
            }

            // Multi-word proper-noun bigrams (`Wispr Flow`, `Aqua Voice`, `Claude Code`, `Apple Silicon`).
            if idx > 0 && token.adjacentToPrev && token.lineIndex == tokens[idx - 1].lineIndex {
                let prev = tokens[idx - 1]
                if !prev.isFile && !prev.isFlag,
                    let bigram = keepProperBigram(
                        prev.text, token.text, prevSentenceStart: prev.sentenceStart)
                {
                    record(
                        bigram, weight: weight, line: token.lineIndex,
                        to: &scores, firstMap: &firstIndex, lastLineMap: &lastLine, formMap: &form,
                        checkKnown: true)
                }
            }
        }

        func rank(
            _ scoreMap: [String: Int], firstMap: [String: Int], lastLineMap: [String: Int],
            formMap: [String: String], cap: Int
        ) -> [String] {
            let sortedKeys = scoreMap.keys.sorted { a, b in
                let sa = scoreMap[a] ?? 0
                let sb = scoreMap[b] ?? 0
                if sa != sb { return sa > sb }
                if useRecencyBoost {
                    let la = lastLineMap[a] ?? -1
                    let lb = lastLineMap[b] ?? -1
                    if la != lb { return la > lb }
                }
                return (firstMap[a] ?? 0) < (firstMap[b] ?? 0)
            }
            return sortedKeys.prefix(cap).compactMap { formMap[$0] }
        }

        return ExtractedVocabulary(
            terms: rank(
                scores, firstMap: firstIndex, lastLineMap: lastLine, formMap: form, cap: maxTerms),
            variableNames: rank(
                varScores, firstMap: varFirst, lastLineMap: varLastLine, formMap: varForm,
                cap: maxStructuredPerKind),
            repoFiles: rank(
                fileScores, firstMap: fileFirst, lastLineMap: fileLastLine, formMap: fileForm,
                cap: maxStructuredPerKind)
        )
    }

    private static func isCodeVariableIdentifier(_ token: String) -> Bool {
        if token.contains("_") { return true }
        let letters = token.filter(\.isLetter)
        guard !letters.isEmpty else { return false }
        let hasUpper = letters.contains(where: \.isUppercase)
        let hasLower = letters.contains(where: \.isLowercase)
        if hasUpper && hasLower {
            // camelCase (`streamRefine`) or PascalCase (`ScreenVocabulary`, `FluidAudio`)
            return token.first?.isLowercase == true || token.dropFirst().contains(where: \.isUppercase)
        }
        return false
    }

    private static func isProperNounWord(_ word: String) -> Bool {
        guard word.count >= 2, word.count <= 24 else { return false }
        guard let first = word.first, first.isLetter, first.isUppercase else { return false }
        guard word.allSatisfy({ $0.isLetter || $0.isNumber }) else { return false }
        let lower = word.lowercased()
        if stoplist.contains(lower) || bigramStopwords.contains(lower) { return false }
        // Exclude all-caps headings > 4 chars; allow TitleCase, CamelCase, or short acronyms like `AI`/`ML`.
        let letters = word.filter(\.isLetter)
        if letters.allSatisfy(\.isUppercase) && letters.count > 4 { return false }
        return true
    }

    private static func keepProperBigram(
        _ first: String, _ second: String, prevSentenceStart: Bool
    ) -> String? {
        guard isProperNounWord(first), isProperNounWord(second) else { return nil }
        // At sentence start, require at least one word to be clearly distinctive (not plain common English)
        // or both words to be proper-noun shaped and >= 3 chars (e.g., "Wispr Flow", "Claude Code").
        let combined = "\(first) \(second)"
        guard combined.count <= maxBigramLength else { return nil }
        if prevSentenceStart {
            // Avoid matching ordinary sentence-initial phrases where first word is short/common.
            if first.count < 4 && !first.dropFirst().contains(where: \.isUppercase) { return nil }
        }
        return combined
    }

    /// Recognize filenames (`pa.metal`, `Cargo.toml`, `src/lib.rs`, `asr_uncertainty.py`) and
    /// dotfiles (`.zshrc`, `.gitignore`), while excluding plain version numbers (`v1.2`) and units (`2.5GHz`).
    static func isCodeFilename(_ token: String) -> Bool {
        let lower = token.lowercased()
        if knownDotfiles.contains(lower) { return true }
        // Strip leading path components for extension check.
        let base = token.split(separator: "/").last.map(String.init) ?? token
        if knownDotfiles.contains(base.lowercased()) { return true }
        guard let dot = base.lastIndex(of: "."), dot != base.startIndex else { return false }
        let stem = base[..<dot]
        let ext = base[base.index(after: dot)...].lowercased()
        guard !stem.isEmpty, codeFileExtensions.contains(String(ext)) else { return false }
        // Stem must have at least one letter or underscore so `1.2` / `3.14` never match.
        return stem.contains { $0.isLetter || $0 == "_" }
    }

    /// Words of letters, digits, `-`, `_`, `.`, and `/` (when part of a filename/path or CLI flag),
    /// each marked with sentence start, line index, and adjacency for bigram mining.
    private static func tokenize(_ text: String) -> [Token] {
        var tokens: [Token] = []
        var current = ""
        var sentenceStart = true
        var pendingTerminator = false
        var lineIndex = 0
        var spaceOnlySinceLast = false
        let chars = Array(text)

        func flushRaw(_ raw: String, adjacent: Bool) {
            guard !raw.isEmpty else { return }
            // CLI flag (`--no-wait`, `--draft`, `--max-tokens`): preserve leading `--`.
            if raw.hasPrefix("--") {
                let flagBody = raw.dropFirst(2).trimmingCharacters(in: CharacterSet(charactersIn: "-_."))
                if flagBody.count >= 2, flagBody.contains(where: \.isLetter),
                    flagBody.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" })
                {
                    tokens.append(
                        Token(
                            text: "--" + flagBody,
                            sentenceStart: false,
                            lineIndex: lineIndex,
                            adjacentToPrev: false,
                            isFile: false,
                            isFlag: true))
                    sentenceStart = false
                    return
                }
            }
            // Strip trailing punctuation dots (e.g., sentence-ending `pa.metal.`).
            let edgeCleaned = raw.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            let fileCandidate = edgeCleaned.hasSuffix(".") && !knownDotfiles.contains(edgeCleaned.lowercased())
                ? String(edgeCleaned.dropLast())
                : edgeCleaned
            if isCodeFilename(fileCandidate) {
                let finalName = fileCandidate.contains("/")
                    ? (fileCandidate.split(separator: "/").last.map(String.init) ?? fileCandidate)
                    : fileCandidate
                tokens.append(
                    Token(
                        text: finalName,
                        sentenceStart: false,
                        lineIndex: lineIndex,
                        adjacentToPrev: false,
                        isFile: true,
                        isFlag: false))
                sentenceStart = false
                return
            }
            // Versioned model name with dot (`LFM3-1.7B`, `Qwen4-35B`, `GLM-5.3`, `GPT-4.5`):
            // keep intact when it contains a hyphen + letter + digit.
            let strippedDot = raw.trimmingCharacters(in: CharacterSet(charactersIn: ".-_/"))
            if strippedDot.contains("."), strippedDot.contains("-"),
                strippedDot.contains(where: \.isLetter), strippedDot.contains(where: \.isNumber),
                !isUnitNumber(strippedDot.lowercased())
            {
                tokens.append(
                    Token(
                        text: strippedDot,
                        sentenceStart: sentenceStart,
                        lineIndex: lineIndex,
                        adjacentToPrev: adjacent,
                        isFile: false,
                        isFlag: false))
                sentenceStart = false
                return
            }
            // Otherwise split on `.` and `/` so `v1.2` or `foo/bar` behaves like standard words.
            let subparts = raw.split(whereSeparator: { $0 == "." || $0 == "/" })
            var firstSub = true
            for sub in subparts {
                let trimmed = String(sub).trimmingCharacters(in: CharacterSet(charactersIn: "-_"))
                if !trimmed.isEmpty {
                    tokens.append(
                        Token(
                            text: trimmed,
                            sentenceStart: firstSub ? sentenceStart : false,
                            lineIndex: lineIndex,
                            adjacentToPrev: firstSub && adjacent,
                            isFile: false,
                            isFlag: false))
                    sentenceStart = false
                    firstSub = false
                }
            }
        }

        var idx = 0
        while idx < chars.count {
            let ch = chars[idx]
            let next: Character? = idx + 1 < chars.count ? chars[idx + 1] : nil
            let isInternalDot =
                ch == "."
                && ((current.isEmpty && next?.isLetter == true)  // dotfile `.zshrc`
                    || (!current.isEmpty && (next?.isLetter == true || next?.isNumber == true)))
            let isInternalSlash =
                ch == "/" && !current.isEmpty && (next?.isLetter == true || next?.isNumber == true || next == ".")

            if ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || isInternalDot || isInternalSlash {
                if pendingTerminator {
                    pendingTerminator = false
                }
                current.append(ch)
                idx += 1
                continue
            }

            let hadWord = !current.isEmpty
            if hadWord {
                flushRaw(current, adjacent: spaceOnlySinceLast)
                current = ""
                spaceOnlySinceLast = false
            }

            if ch.isNewline {
                lineIndex += 1
                sentenceStart = true
                pendingTerminator = false
                spaceOnlySinceLast = false
            } else if ch == "." || ch == "!" || ch == "?" || ch == ":" {
                pendingTerminator = true
                spaceOnlySinceLast = false
            } else if ch.isWhitespace {
                if pendingTerminator {
                    sentenceStart = true
                    spaceOnlySinceLast = false
                } else {
                    spaceOnlySinceLast = true
                }
                pendingTerminator = false
            } else if !hadWord && pendingTerminator {
                spaceOnlySinceLast = false
            } else {
                spaceOnlySinceLast = false
            }
            idx += 1
        }
        if !current.isEmpty {
            flushRaw(current, adjacent: spaceOnlySinceLast)
        }
        return tokens
    }

    /// The term to keep for one token, or nil.
    static func keep(_ token: String, sentenceStart: Bool) -> String? {
        let length = token.count
        guard length >= 2, length <= maxTokenLength else { return nil }
        let lower = token.lowercased()
        if stoplist.contains(lower) { return nil }
        let letters = token.filter { $0.isLetter }
        guard !letters.isEmpty else { return nil }  // numbers, times (`10:30` splits to digits)
        let hasDigit = token.contains { $0.isNumber }
        let hasUpper = letters.contains { $0.isUppercase }
        let hasLower = letters.contains { $0.isLowercase }
        if isOrdinal(lower) || isUnitNumber(lower) || isHexHash(lower) { return nil }

        if token.contains("-") || token.contains("_") {
            if hyphenStoplist.contains(lower) { return nil }
            let parts = token.split(whereSeparator: { $0 == "-" || $0 == "_" })
            guard parts.count >= 2, parts.allSatisfy({ !$0.isEmpty }), length >= 3 else {
                return nil
            }
            // `2024-11-21`, `10-20`: no letters in most parts is a date or a range.
            // Versioned models (`GPT-4o`, `LFM3-1.7B`, `Qwen4-35B`, `Canto-2`) always have a
            // letter-bearing first part (and a dot/letter/digit version suffix).
            let partsWithLetters = parts.filter { $0.contains { $0.isLetter } }.count
            guard partsWithLetters * 2 >= parts.count else { return nil }
            return token
        }
        if hasDigit {
            // `M4`, `LFM3`, `RTX3090`; lowercase two-character pairs (`v2`) say too little.
            if length == 2 && !hasUpper { return nil }
            return token
        }
        // Letters only from here.
        if hasUpper && !hasLower {
            // `API`, `CUDA`, `VRAM`; longer all-caps runs are shouting or headings.
            return (2...6).contains(length) ? token : nil
        }
        guard length >= 3 else { return nil }
        if !hasUpper { return nil }  // plain lowercase word
        let first = token.first!
        let innerUpper = token.dropFirst().contains { $0.isUppercase }
        if innerUpper || first.isLowercase {
            return token  // `FluidAudio`, `OpenCode`, `iPhone`, `macOS`
        }
        // Capitalized word: a proper noun only mid-sentence.
        return sentenceStart ? nil : token
    }

    static func isOrdinal(_ lower: String) -> Bool {
        for suffix in ["st", "nd", "rd", "th"] where lower.hasSuffix(suffix) {
            let digits = lower.dropLast(2)
            if !digits.isEmpty && digits.allSatisfy({ $0.isASCII && $0.isNumber }) { return true }
        }
        return false
    }

    /// A number with a unit suffix: `100ms`, `1.5gb`, `1080p`, `30x`, `48khz`.
    static func isUnitNumber(_ lower: String) -> Bool {
        guard let first = lower.first, first.isNumber else { return false }
        let digitsEnd = lower.firstIndex { !($0.isNumber || $0 == ".") } ?? lower.endIndex
        guard digitsEnd != lower.endIndex else { return false }
        return unitSuffixes.contains(String(lower[digitsEnd...]))
    }

    /// Commit hashes and hex ids: 6+ hex characters with a digit, or a `0x` literal.
    static func isHexHash(_ lower: String) -> Bool {
        if lower.hasPrefix("0x"), lower.count > 2,
            lower.dropFirst(2).allSatisfy({ $0.isHexDigit })
        {
            return true
        }
        guard lower.count >= 6, lower.allSatisfy({ $0.isHexDigit }) else { return false }
        return lower.contains { $0.isNumber }
    }
}

/// Bounds of one accessibility walk, pure so tests can drive them.
struct ScreenVocabularyBudget {
    static let maxElements = 1_500
    static let maxDepth = 40
    static let maxBytes = 32 * 1024
    static let deadlineSeconds: TimeInterval = 0.15
    static let maxValueChars = 4_096
    static let messagingTimeout: Float = 0.25

    static let secureRole = "AXSecureTextField"

    /// A password field (by role or subrole) is never read, nor anything inside it.
    static func isSecure(role: String?, subrole: String?) -> Bool {
        role == secureRole || subrole == secureRole
    }

    enum ValueRead: Equatable {
        /// Read `AXValue` (short enough, or the length is unknown).
        case full
        /// Too long: read only the visible range, never the whole document.
        case visibleRange
    }

    static func valueRead(numberOfCharacters: Int?) -> ValueRead {
        guard let numberOfCharacters, numberOfCharacters > maxValueChars else { return .full }
        return .visibleRange
    }

    /// Whether the walk may visit another element.
    static func mayContinue(elements: Int, bytes: Int, elapsed: TimeInterval) -> Bool {
        elements < maxElements && bytes < maxBytes && elapsed < deadlineSeconds
    }
}

/// Reads the focused window's accessibility text, bounded and private-app aware.
enum ScreenVocabularyReader {
    private static let log = Logger(subsystem: "com.phonon.bar", category: "screen-vocabulary")

    /// The policy half of the read: never Phonon itself, never an unidentified or private app.
    static func allows(pid: pid_t, bundleID: String?, denylist: [String], ownPID: pid_t) -> Bool {
        guard pid > 0, pid != ownPID else { return false }
        let normalized = bundleID?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !normalized.isEmpty else { return false }
        return !ContextPolicy.isDenied(bundleID: normalized, host: nil, denylist: denylist)
    }

    /// Blocking AX; call off the main thread. Nil when refused or nothing was read.
    static func readFocusedWindowText(
        pid: pid_t, bundleID: String?, denylist: [String], ownPID: pid_t
    ) -> String? {
        guard allows(pid: pid, bundleID: bundleID, denylist: denylist, ownPID: ownPID),
            AXIsProcessTrusted()
        else { return nil }
        let started = Date()
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, ScreenVocabularyBudget.messagingTimeout)
        guard let window: AXUIElement = copyAttribute(app, kAXFocusedWindowAttribute) else {
            return nil
        }
        var queue: [(element: AXUIElement, depth: Int)] = [(window, 0)]
        var head = 0
        var visited = 0
        var bytes = 0
        var pieces: [String] = []
        func add(_ piece: String?) {
            guard let piece else { return }
            let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            let room = ScreenVocabularyBudget.maxBytes - bytes
            guard room > 0 else { return }
            var kept = trimmed
            if kept.utf8.count > room {
                kept = String(decoding: kept.utf8.prefix(room), as: UTF8.self)
            }
            bytes += kept.utf8.count
            pieces.append(kept)
        }
        while head < queue.count,
            ScreenVocabularyBudget.mayContinue(
                elements: visited, bytes: bytes, elapsed: Date().timeIntervalSince(started))
        {
            let (element, depth) = queue[head]
            head += 1
            visited += 1
            let role: String? = copyAttribute(element, kAXRoleAttribute)
            let subrole: String? = copyAttribute(element, kAXSubroleAttribute)
            if ScreenVocabularyBudget.isSecure(role: role, subrole: subrole) { continue }
            add(copyAttribute(element, kAXTitleAttribute))
            add(readValue(element))
            add(copyAttribute(element, kAXDescriptionAttribute))
            guard depth + 1 < ScreenVocabularyBudget.maxDepth else { continue }
            let room = ScreenVocabularyBudget.maxElements - (queue.count - head) - visited
            guard room > 0 else { continue }
            var children: CFArray?
            let status = AXUIElementCopyAttributeValues(
                element, kAXChildrenAttribute as CFString, 0, room, &children)
            guard status == .success, let children = children as? [AXUIElement] else { continue }
            for child in children { queue.append((child, depth + 1)) }
        }
        let elapsedMs = Int(Date().timeIntervalSince(started) * 1_000)
        // Never the text: only how much was walked.
        log.debug(
            "focused window read: \(visited) elements, \(bytes) bytes, \(elapsedMs) ms")
        return pieces.isEmpty ? nil : pieces.joined(separator: "\n")
    }

    /// The element's text value, never materializing a huge document: past
    /// `maxValueChars` only the visible range is read, and nothing if that is unavailable.
    private static func readValue(_ element: AXUIElement) -> String? {
        let count: Int? = copyAttribute(element, kAXNumberOfCharactersAttribute)
        switch ScreenVocabularyBudget.valueRead(numberOfCharacters: count) {
        case .full:
            guard let value: String = copyAttribute(element, kAXValueAttribute) else { return nil }
            return value.count > ScreenVocabularyBudget.maxValueChars
                ? String(value.prefix(ScreenVocabularyBudget.maxValueChars)) : value
        case .visibleRange:
            var rangeValue: CFTypeRef?
            guard
                AXUIElementCopyAttributeValue(
                    element, kAXVisibleCharacterRangeAttribute as CFString, &rangeValue)
                    == .success,
                let rangeValue, CFGetTypeID(rangeValue) == AXValueGetTypeID()
            else { return nil }
            let axRange = rangeValue as! AXValue
            var range = CFRange()
            guard AXValueGetValue(axRange, .cfRange, &range), range.length > 0 else { return nil }
            range.length = min(range.length, ScreenVocabularyBudget.maxValueChars)
            guard let bounded = AXValueCreate(.cfRange, &range) else { return nil }
            var text: CFTypeRef?
            guard
                AXUIElementCopyParameterizedAttributeValue(
                    element, kAXStringForRangeParameterizedAttribute as CFString, bounded, &text)
                    == .success
            else { return nil }
            return text as? String
        }
    }

    private static func copyAttribute<T>(_ element: AXUIElement, _ name: String) -> T? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success,
            let value
        else { return nil }
        if T.self == AXUIElement.self {
            guard CFGetTypeID(value) == AXUIElementGetTypeID() else { return nil }
            return (value as! T)
        }
        return value as? T
    }
}

/// Single-flight generation tracker: one read per dictation, and a read that finishes after
/// its dictation was cancelled or superseded is dropped.
struct ScreenVocabularySession {
    private(set) var generation = 0
    private var inFlight: Int?

    /// A new dictation's read; any earlier one becomes stale.
    mutating func begin() -> Int {
        generation += 1
        inFlight = generation
        return generation
    }

    /// The dictation ended or was dropped: whatever is in flight is stale.
    mutating func cancel() {
        generation += 1
        inFlight = nil
    }

    /// Whether a finished read may be used. True once, for the current read only.
    mutating func accept(_ token: Int) -> Bool {
        guard let inFlight, inFlight == token, token == generation else { return false }
        self.inFlight = nil
        return true
    }

    var isReading: Bool { inFlight != nil }
}

/// Per-app least-recently-used cache of screen vocabulary terms, strictly
/// respecting `ContextPolicy` privacy rules so denied apps and hosts are never
/// stored or recalled.
struct ScreenVocabularyLRU {
    let maxTermsPerApp: Int
    let maxApps: Int
    /// Terms stored oldest-to-newest per normalized bundle ID.
    private var termsByApp: [String: [String]] = [:]
    /// Normalized bundle IDs ordered oldest-to-newest for LRU eviction.
    private var appOrder: [String] = []

    init(maxTermsPerApp: Int = 96, maxApps: Int = 64) {
        self.maxTermsPerApp = max(0, maxTermsPerApp)
        self.maxApps = max(1, maxApps)
    }

    /// Record terms observed in `bundleID` (and optional browser `host`).
    /// Denied apps/hosts and missing bundle IDs are ignored completely.
    mutating func record(
        terms: [String], bundleID: String?, host: String?, denylist: [String]
    ) {
        guard maxTermsPerApp > 0,
            !ContextPolicy.isDenied(bundleID: bundleID, host: host, denylist: denylist),
            let appKey = Self.normalizedBundleID(bundleID)
        else { return }

        var entries = termsByApp[appKey] ?? []
        for raw in terms {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let lower = trimmed.lowercased()
            entries.removeAll { $0.lowercased() == lower }
            entries.append(trimmed)
        }
        if entries.count > maxTermsPerApp {
            entries.removeFirst(entries.count - maxTermsPerApp)
        }
        if !entries.isEmpty {
            termsByApp[appKey] = entries
            appOrder.removeAll { $0 == appKey }
            appOrder.append(appKey)
            while appOrder.count > maxApps {
                let evicted = appOrder.removeFirst()
                termsByApp.removeValue(forKey: evicted)
            }
        }
    }

    /// Most-recently-seen terms for `bundleID`, or empty when denied/missing.
    func terms(for bundleID: String?, host: String?, denylist: [String]) -> [String] {
        guard !ContextPolicy.isDenied(bundleID: bundleID, host: host, denylist: denylist),
            let appKey = Self.normalizedBundleID(bundleID),
            let entries = termsByApp[appKey]
        else { return [] }
        return Array(entries.reversed())
    }

    /// Merge `fresh` terms ahead of cached LRU terms for `bundleID`,
    /// deduplicated case-insensitively and capped at `limit`.
    func mergedTerms(
        fresh: [String],
        bundleID: String?,
        host: String?,
        denylist: [String],
        limit: Int = ScreenVocabularyExtractor.defaultMaxTerms
    ) -> [String] {
        guard limit > 0,
            !ContextPolicy.isDenied(bundleID: bundleID, host: host, denylist: denylist)
        else { return [] }

        var result = [String]()
        result.reserveCapacity(limit)
        var seen = Set<String>()

        func appendIfNew(_ raw: String) -> Bool {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return false }
            let key = trimmed.lowercased()
            guard seen.insert(key).inserted else { return false }
            result.append(trimmed)
            return result.count >= limit
        }

        for term in fresh {
            if appendIfNew(term) { return result }
        }
        for term in terms(for: bundleID, host: host, denylist: denylist) {
            if appendIfNew(term) { return result }
        }
        return result
    }

    private static func normalizedBundleID(_ bundleID: String?) -> String? {
        guard let raw = bundleID?.trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else { return nil }
        return raw.lowercased()
    }
}
