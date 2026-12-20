import Foundation

/// A candidate term extracted from a user's post-dictation edit.
struct AutoLearnCandidate: Equatable {
    let phrase: String
    let observedSource: String?
    let screenConfirmed: Bool

    init(phrase: String, observedSource: String? = nil, screenConfirmed: Bool = false) {
        self.phrase = phrase
        self.observedSource = observedSource
        self.screenConfirmed = screenConfirmed
    }
}

/// The exact dictionary mutations applied by one auto-learn pass, so Undo can
/// revert only what that dictation added without disturbing other entries.
struct AutoLearnedBatch: Equatable {
    static let source = "auto-learn:user-edit"

    enum Change: Equatable {
        case addedEntry(id: String)
        case addedSpokenForm(entryID: String, form: String, priorLastUsed: UInt64?)
    }

    let changes: [Change]
    var addedPhrases: [String]

    var isEmpty: Bool { changes.isEmpty }
}

/// Eligibility and ranking rules for auto-learning terms from user edits.
enum AutoLearnPolicy {
    static let maxPerDictation = 4
    static let maxPhraseWords = 4
    static let maxPhraseLength = 64

    /// Common English function words and fillers that should never be learned
    /// as standalone dictionary entries.
    static let stopwords: Set<String> = [
        "a", "an", "the", "this", "that", "these", "those", "some", "any", "every", "each",
        "either", "neither", "no", "none", "all", "both", "half", "many", "much", "more", "most",
        "few", "less", "least", "other", "another", "such", "what", "which", "whose",
        "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "yourselves",
        "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "we", "us", "our", "ours", "ourselves", "they", "them", "their", "theirs", "themselves",
        "who", "whom", "someone", "anyone", "everyone", "nobody", "something", "anything",
        "everything", "nothing",
        "and", "or", "but", "nor", "yet", "so", "for", "if", "then", "else", "than", "as",
        "at", "by", "from", "in", "into", "of", "off", "on", "onto", "out", "over", "under",
        "up", "down", "to", "with", "without", "about", "above", "across", "after", "against",
        "along", "among", "around", "before", "behind", "below", "beneath", "beside", "between",
        "beyond", "during", "except", "near", "per", "since", "through", "throughout", "toward",
        "towards", "until", "upon", "via", "within", "because", "while", "although", "though",
        "unless", "whether",
        "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "done", "will", "would", "shall", "should", "can", "could",
        "may", "might", "must",
        "not", "very", "too", "also", "just", "only", "even", "still", "already", "now", "here",
        "there", "where", "when", "why", "how", "well", "really", "actually", "basically",
        "literally", "okay", "ok", "yes", "yeah", "yep", "nope", "um", "uh", "like", "hey", "hi",
        "hello", "bye", "thanks", "please", "sorry",
    ]

    /// Contraction stems that combine with `'s`, `'re`, `'ve`, `'ll`, `'d`, `'m`.
    private static let contractionStems: Set<String> = [
        "i", "you", "he", "she", "it", "we", "they", "that", "there", "here", "what", "who",
        "where", "when", "why", "how", "let", "someone", "anyone", "everyone", "nobody",
        "something", "anything", "everything", "nothing", "y",
    ]

    private static let explicitContractions: Set<String> = [
        "ain't", "can't", "won't", "shan't", "y'all", "o'clock", "ma'am",
    ]

    /// Common ordinary English hyphenated compounds that are not technical identifiers.
    private static let commonHyphenCompounds: Set<String> = [
        "e-mail", "built-in", "real-time", "so-called", "long-term", "short-term", "well-known",
        "up-to-date", "follow-up", "sign-in", "sign-up", "log-in", "opt-in", "opt-out",
        "add-on", "check-in", "one-time", "full-screen", "drag-and-drop", "read-only",
        "high-quality", "low-latency", "end-to-end", "self-hosted", "open-source",
    ]

    private static let identifierSymbols: Set<Character> = ["_", ".", "+", "#", "/", "@"]

    /// High-frequency single English words and brand/hardware words that must NEVER be
    /// attached as exact `spokenForms` replacement rules on auto-learned entries (so e.g.
    /// `Phonon` or `FluidAudio` never learns a rule overwriting `"iPhone"` or `"forward"`).
    static let dangerousSingleSpokenForms: Set<String> = [
        "iphone", "ipad", "macbook", "forward", "phone", "fluid", "audio", "voice", "video",
        "window", "screen", "cursor", "code", "file", "files", "model", "models", "stream",
        "light", "night", "right", "might", "fight", "site", "write", "white", "solid",
        "check", "track", "stack", "block", "clock", "click", "quick", "work", "word", "world",
        "power", "paper", "water", "order", "other", "after", "under", "never", "every",
        "first", "point", "place", "space", "state", "start", "smart", "short", "small",
        "large", "great", "group", "build", "clean", "clear", "close", "local", "total",
        "final", "level", "value", "table", "label", "panel", "index", "input", "output",
        "error", "debug", "agent", "token", "cache", "patch", "batch", "match", "watch",
        "catch", "fetch", "merge", "branch", "change", "charge", "chance", "choice", "course",
        "source", "force", "focus", "board", "frame", "train", "brain", "chain", "plain",
        "claim", "scale", "score", "store", "share", "shape", "shift", "sleep", "speed",
        "spend", "split", "stage", "stand", "stick", "still", "stock", "stone", "story",
        "style", "super", "sweet", "taste", "teach", "terms", "theme", "thick", "thing",
        "think", "third", "three", "throw", "tight", "times", "title", "today", "topic",
        "touch", "tough", "tower", "trade", "trail", "treat", "trend", "trial", "trick",
        "tried", "trust", "truth", "twice", "union", "unity", "until", "upper", "usage",
        "usual", "valid", "visit", "vital", "waste", "wheel", "whole", "wrong", "wrote",
        "yield", "young", "open", "note", "notes", "test", "tests", "time", "line", "lines",
        "name", "names", "data", "text", "chat", "mail", "email", "send", "sent", "copy",
        "paste", "edit", "save", "read", "load", "sync", "push", "pull", "diff", "logs",
    ]

    /// Whether `observedSource` is safe to save as a `spokenForm` mapping onto `phrase`
    /// without risking common-English-word poisoning in future dictations.
    static func isSafeSpokenForm(_ observedSource: String?, for phrase: String) -> Bool {
        guard let raw = observedSource?.trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty,
            raw.caseInsensitiveCompare(phrase) != .orderedSame
        else { return false }
        let words = raw.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !words.isEmpty else { return false }
        if words.count == 1 {
            let word = words[0]
            let lower = word.lowercased()
            if stopwords.contains(lower) || isContraction(word) { return false }
            if dangerousSingleSpokenForms.contains(lower) { return false }
            // Very short plain alphabetic single words (<= 4 chars) are too collision-prone
            // as global exact replacement triggers.
            if word.count <= 4 && word.allSatisfy(\.isLetter) { return false }
        }
        return true
    }

    /// Whether a candidate is high enough confidence to auto-add to the dictionary.
    static func isEligible(_ candidate: AutoLearnCandidate) -> Bool {
        let phrase = candidate.phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        guard phrase.count >= 2, phrase.count <= maxPhraseLength else { return false }
        guard !phrase.contains(where: \.isNewline) else { return false }
        guard phrase.contains(where: \.isLetter) else { return false }

        let words = phrase.split(whereSeparator: \.isWhitespace).map(String.init)
        guard !words.isEmpty, words.count <= maxPhraseWords else { return false }

        if words.count == 1 {
            let word = words[0]
            let lower = word.lowercased()
            if stopwords.contains(lower) || isContraction(word) { return false }
        } else {
            let allNoise = words.allSatisfy { word in
                let lower = word.lowercased()
                return stopwords.contains(lower) || isContraction(word)
            }
            if allNoise { return false }
        }

        if candidate.screenConfirmed {
            return true
        }

        return shapeTier(for: words) > 0
    }

    /// Filter, deduplicate case-insensitively, prioritize by confidence, cap at
    /// `limit`, and return the selected candidates in their original input order.
    static func select(
        _ candidates: [AutoLearnCandidate], limit: Int = maxPerDictation
    ) -> [AutoLearnCandidate] {
        guard limit > 0, !candidates.isEmpty else { return [] }

        struct IndexedCandidate {
            let index: Int
            let candidate: AutoLearnCandidate
            let rank: (Int, Int)
        }

        var byKey: [String: IndexedCandidate] = [:]
        for (index, raw) in candidates.enumerated() {
            guard isEligible(raw) else { continue }
            let cleanPhrase = raw.phrase.trimmingCharacters(in: .whitespacesAndNewlines)
            let cleanSource = raw.observedSource?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let normalizedSource = (cleanSource?.isEmpty == false) ? cleanSource : nil
            let cleaned = AutoLearnCandidate(
                phrase: cleanPhrase,
                observedSource: normalizedSource,
                screenConfirmed: raw.screenConfirmed)
            let key = cleanPhrase.lowercased()
            let rank = priorityRank(for: cleaned)

            if let existing = byKey[key] {
                let mergedSource = existing.candidate.observedSource ?? cleaned.observedSource
                if rank > existing.rank {
                    let upgraded = AutoLearnCandidate(
                        phrase: cleaned.phrase,
                        observedSource: cleaned.observedSource ?? existing.candidate.observedSource,
                        screenConfirmed: cleaned.screenConfirmed || existing.candidate.screenConfirmed)
                    byKey[key] = IndexedCandidate(
                        index: existing.index, candidate: upgraded, rank: priorityRank(for: upgraded))
                } else if existing.candidate.observedSource == nil, let mergedSource {
                    let upgraded = AutoLearnCandidate(
                        phrase: existing.candidate.phrase,
                        observedSource: mergedSource,
                        screenConfirmed: existing.candidate.screenConfirmed)
                    byKey[key] = IndexedCandidate(
                        index: existing.index, candidate: upgraded, rank: existing.rank)
                }
            } else {
                byKey[key] = IndexedCandidate(index: index, candidate: cleaned, rank: rank)
            }
        }

        let topRanked = byKey.values.sorted { lhs, rhs in
            if lhs.rank != rhs.rank { return lhs.rank > rhs.rank }
            return lhs.index < rhs.index
        }.prefix(limit)

        return topRanked
            .sorted { $0.index < $1.index }
            .map(\.candidate)
    }

    private static func priorityRank(for candidate: AutoLearnCandidate) -> (Int, Int) {
        let words = candidate.phrase.split(whereSeparator: \.isWhitespace).map(String.init)
        return (candidate.screenConfirmed ? 1 : 0, shapeTier(for: words))
    }

    /// Classifies how distinctive a phrase's surface form is:
    /// 3 = CamelCase / mixed-case / acronym / multi-word proper noun
    /// 2 = capitalized proper noun
    /// 1 = lowercase identifier (digits, underscores, technical hyphens, symbols)
    /// 0 = ordinary lowercase words
    private static func shapeTier(for words: [String]) -> Int {
        var hasMixedOrAcronym = false
        var hasCapitalized = false
        var hasIdentifier = false

        for word in words {
            if isMixedCaseOrAcronym(word) {
                hasMixedOrAcronym = true
            }
            if startsWithUppercase(word) {
                hasCapitalized = true
            }
            if isIdentifierToken(word) {
                hasIdentifier = true
            }
        }

        if hasMixedOrAcronym || (words.count > 1 && hasCapitalized) {
            return 3
        }
        if hasCapitalized {
            return 2
        }
        if hasIdentifier {
            return 1
        }
        return 0
    }

    private static func startsWithUppercase(_ word: String) -> Bool {
        guard let firstLetter = word.first(where: \.isLetter) else { return false }
        return firstLetter.isUppercase
    }

    private static func isMixedCaseOrAcronym(_ word: String) -> Bool {
        let letters = word.filter(\.isLetter)
        guard letters.count >= 2 else { return false }
        let upperCount = letters.filter(\.isUppercase).count
        if upperCount == letters.count {
            return true
        }
        // Any uppercase character after the first letter (e.g., PufferLib, cuBLAS, macOS).
        return letters.dropFirst().contains(where: \.isUppercase)
    }

    private static func isIdentifierToken(_ word: String) -> Bool {
        if word.contains(where: \.isNumber) {
            return true
        }
        if word.contains(where: { identifierSymbols.contains($0) }) {
            let stripped = word.trimmingCharacters(in: CharacterSet(charactersIn: "._+#/@"))
            if stripped.contains(where: \.isLetter) {
                return true
            }
        }
        if word.contains("-") {
            let lower = word.lowercased()
            if commonHyphenCompounds.contains(lower) {
                return false
            }
            let parts = word.split(separator: "-")
            if parts.count >= 2 && parts.contains(where: { $0.contains(where: \.isLetter) }) {
                return true
            }
        }
        return false
    }

    private static func isContraction(_ word: String) -> Bool {
        let normalized = word.replacingOccurrences(of: "\u{2019}", with: "'").lowercased()
        guard normalized.contains("'") else { return false }
        if explicitContractions.contains(normalized) {
            return true
        }
        if normalized.hasSuffix("n't") {
            let stem = normalized.dropLast(3)
            return !stem.isEmpty && stem.allSatisfy(\.isLetter)
        }
        let suffixes = ["'re", "'ve", "'ll", "'d", "'m", "'s"]
        for suffix in suffixes where normalized.hasSuffix(suffix) {
            let stem = String(normalized.dropLast(suffix.count))
            if contractionStems.contains(stem) {
                return true
            }
        }
        return false
    }
}

@MainActor
extension NativeAppStore {
    /// Convenience helper for inserting a dictionary entry by phrase and optional replacement.
    func addDictionaryEntry(
        phrase: String, replacement: String? = nil, spokenForms: [String] = []
    ) {
        upsertDictionary(
            originalID: nil, phrase: phrase, replacement: replacement, spokenForms: spokenForms)
    }

    /// Filter, rank, and persist high-confidence auto-learned edit candidates,
    /// returning a batch describing the exact changes made for Undo.
    @discardableResult
    func applyAutoLearned(
        candidates: [AutoLearnCandidate],
        nowUnixMs: UInt64 = UInt64(Date().timeIntervalSince1970 * 1_000)
    ) -> AutoLearnedBatch {
        let selected = AutoLearnPolicy.select(candidates)
        guard !selected.isEmpty else {
            return AutoLearnedBatch(changes: [], addedPhrases: [])
        }

        let same = { (lhs: String, rhs: String) in
            lhs.caseInsensitiveCompare(rhs) == .orderedSame
        }

        var entries = dictionaryEntries
        var changes: [AutoLearnedBatch.Change] = []
        var addedPhrases: [String] = []

        for candidate in selected {
            let phrase = candidate.phrase
            let observed = candidate.observedSource?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let cleanObserved: String? = {
                guard let observed,
                    AutoLearnPolicy.isSafeSpokenForm(observed, for: phrase)
                else { return nil }
                return observed
            }()

            if let index = entries.firstIndex(where: {
                $0.replacement == nil && same($0.phrase, phrase)
            }) {
                let existing = entries[index]
                guard let form = cleanObserved,
                    !same(form, existing.phrase),
                    !existing.spokenForms.contains(where: { same($0, form) })
                else { continue }

                let priorLastUsed = existing.lastUsedUnixMs
                entries[index].spokenForms = (existing.spokenForms + [form]).sorted {
                    $0.localizedCaseInsensitiveCompare($1) == .orderedAscending
                }
                entries[index].lastUsedUnixMs = nowUnixMs
                changes.append(
                    .addedSpokenForm(
                        entryID: existing.id, form: form, priorLastUsed: priorLastUsed))
                addedPhrases.append(existing.phrase)
            } else {
                let spokenForms = cleanObserved.map { [$0] } ?? []
                let entry = NativeDictionaryEntry(
                    phrase: phrase,
                    replacement: nil,
                    spokenForms: spokenForms,
                    source: AutoLearnedBatch.source,
                    starred: false,
                    usageCount: 1,
                    lastUsedUnixMs: nowUnixMs
                )
                entries.append(entry)
                changes.append(.addedEntry(id: entry.id))
                addedPhrases.append(entry.phrase)
            }
        }

        if !changes.isEmpty {
            saveDictionary(entries)
        }
        return AutoLearnedBatch(changes: changes, addedPhrases: addedPhrases)
    }

    /// Revert only the exact entries and spoken forms recorded in `batch`,
    /// leaving all other dictionary entries untouched.
    func undoAutoLearned(_ batch: AutoLearnedBatch) {
        guard !batch.changes.isEmpty else { return }

        var entries = dictionaryEntries
        var didChange = false

        for change in batch.changes.reversed() {
            switch change {
            case let .addedEntry(id):
                let beforeCount = entries.count
                entries.removeAll { $0.id == id }
                if entries.count != beforeCount {
                    didChange = true
                }
            case let .addedSpokenForm(entryID, form, priorLastUsed):
                guard let index = entries.firstIndex(where: { $0.id == entryID }),
                    entries[index].spokenForms.contains(form)
                else { continue }
                entries[index].spokenForms.removeAll { $0 == form }
                entries[index].lastUsedUnixMs = priorLastUsed
                didChange = true
            }
        }

        if didChange {
            saveDictionary(entries)
        }
    }
}
