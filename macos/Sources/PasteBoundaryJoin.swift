import Foundation

/// Adjusts capitalization, trailing sentence punctuation, and boundary spacing
/// so dictated text splices cleanly into surrounding textbox content.
enum PasteBoundaryJoin {
    private static let sentenceEnders: Set<Character> = [".", "!", "?", "。", "！", "？", "…"]
    private static let midSentenceBeforePunctuation: Set<Character> = [",", ";", ")", "]", "—", "–"]
    private static let midSentenceAfterPunctuation: Set<Character> = [",", ";", ":", ")", "]"]
    private static let leadingSpaceAfterPunctuation: Set<Character> = [
        ".", ",", ";", ":", "!", "?", "%", ")", "]", "}", "”", "’",
    ]
    private static let attachingLeadingPunctuation: Set<Character> = [
        ".", ",", ";", ":", "!", "?", ")", "]", "}",
    ]

    static func join(
        text: String, textbox: TextboxContext?, knownProperNouns: [String]
    ) -> String {
        guard !text.isEmpty, let textbox, !textbox.isEmpty else { return text }
        guard text.contains(where: { !$0.isWhitespace }) else { return text }

        var result = text
        let beforeLastLine = lastLine(of: textbox.before)
        let afterFirstLine = firstLine(of: textbox.after)

        if shouldLowercaseStart(
            selected: textbox.selected, beforeLastLine: beforeLastLine
        ) {
            result = lowercaseFirstLetterIfUnprotected(
                result, knownProperNouns: knownProperNouns)
        }

        if shouldStripTrailingPeriod(
            text: result, selected: textbox.selected, afterFirstLine: afterFirstLine
        ) {
            result.removeLast()
        }

        if needsLeadingSpace(before: textbox.before, text: result) {
            result = " " + result
        }

        if needsTrailingSpace(text: result, after: textbox.after) {
            result += " "
        }

        return result
    }

    private static func lastLine(of text: String) -> String {
        guard let idx = text.lastIndex(where: \.isNewline) else { return text }
        return String(text[text.index(after: idx)...])
    }

    private static func firstLine(of text: String) -> String {
        guard let idx = text.firstIndex(where: \.isNewline) else { return text }
        return String(text[..<idx])
    }

    private static func shouldLowercaseStart(selected: String, beforeLastLine: String) -> Bool {
        let trimmedSelected = selected.trimmingCharacters(in: .whitespacesAndNewlines)
        if let firstSelected = trimmedSelected.first, firstSelected.isLetter {
            return firstSelected.isLowercase
        }
        let trimmedBefore = beforeLastLine.trimmingCharacters(in: .whitespaces)
        guard let lastBefore = trimmedBefore.last, !sentenceEnders.contains(lastBefore) else {
            return false
        }
        return lastBefore.isLetter || lastBefore.isNumber
            || midSentenceBeforePunctuation.contains(lastBefore)
    }

    private static func lowercaseFirstLetterIfUnprotected(
        _ text: String, knownProperNouns: [String]
    ) -> String {
        guard let firstIndex = text.firstIndex(where: { !$0.isWhitespace }) else { return text }
        let firstChar = text[firstIndex]
        guard firstChar.isLetter, firstChar.isUppercase else { return text }

        let remainder = text[firstIndex...]
        if isProtectedProperNoun(remainder, knownProperNouns: knownProperNouns) {
            return text
        }

        var updated = text
        updated.replaceSubrange(
            firstIndex...firstIndex,
            with: String(firstChar).lowercased())
        return updated
    }

    private static func isProtectedProperNoun(
        _ text: Substring, knownProperNouns: [String]
    ) -> Bool {
        let firstWord = leadingWord(of: text)
        guard !firstWord.isEmpty else { return false }

        // English pronoun "I" and its contractions ("I'm", "I've", "I'll", "I'd").
        if firstWord == "I" || firstWord.hasPrefix("I'") || firstWord.hasPrefix("I\u{2019}") {
            return true
        }

        // Acronyms (ALLCAPS) and camelCase / PascalCase identifiers with internal uppercase.
        if firstWord.dropFirst().contains(where: \.isUppercase) {
            return true
        }

        let baseWord = possessiveStem(of: firstWord)
        let loweredRemainder = text.lowercased()
        for rawNoun in knownProperNouns {
            let noun = rawNoun.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !noun.isEmpty else { continue }
            if firstWord.caseInsensitiveCompare(noun) == .orderedSame
                || baseWord.caseInsensitiveCompare(noun) == .orderedSame
            {
                return true
            }
            if noun.contains(where: \.isWhitespace) {
                let loweredNoun = noun.lowercased()
                if loweredRemainder.hasPrefix(loweredNoun) {
                    let boundary = loweredRemainder.index(
                        loweredRemainder.startIndex, offsetBy: loweredNoun.count)
                    if boundary == loweredRemainder.endIndex
                        || !(loweredRemainder[boundary].isLetter
                            || loweredRemainder[boundary].isNumber)
                    {
                        return true
                    }
                }
            }
        }
        return false
    }

    private static func leadingWord(of text: Substring) -> String {
        var end = text.startIndex
        while end < text.endIndex {
            let ch = text[end]
            if ch.isLetter || ch.isNumber || ch == "'" || ch == "\u{2019}" {
                end = text.index(after: end)
            } else {
                break
            }
        }
        return String(text[..<end])
    }

    private static func possessiveStem(of word: String) -> String {
        for suffix in ["'s", "\u{2019}s", "'S", "\u{2019}S"] where word.hasSuffix(suffix) {
            return String(word.dropLast(suffix.count))
        }
        return word
    }

    private static func shouldStripTrailingPeriod(
        text: String, selected: String, afterFirstLine: String
    ) -> Bool {
        guard text.hasSuffix("."), !text.hasSuffix("..") else { return false }

        let trimmedSelected = selected.trimmingCharacters(in: .whitespacesAndNewlines)
        if let lastSelected = trimmedSelected.last, sentenceEnders.contains(lastSelected) {
            return false
        }

        let trimmedAfter = afterFirstLine.trimmingCharacters(in: .whitespaces)
        guard let firstAfter = trimmedAfter.first else { return false }
        let afterMidSentence =
            firstAfter.isLowercase || midSentenceAfterPunctuation.contains(firstAfter)
        guard afterMidSentence else { return false }

        let body = text.dropLast()
        guard !body.isEmpty else { return false }
        if body.contains(where: \.isNewline)
            || body.contains(". ") || body.contains("? ") || body.contains("! ")
        {
            return false
        }
        return true
    }

    private static func needsLeadingSpace(before: String, text: String) -> Bool {
        guard let beforeLast = before.last, let textFirst = text.first else { return false }
        guard !beforeLast.isWhitespace, !textFirst.isWhitespace else { return false }
        guard !isCJK(beforeLast), !isCJK(textFirst) else { return false }
        guard !attachingLeadingPunctuation.contains(textFirst) else { return false }
        return beforeLast.isLetter || beforeLast.isNumber
            || leadingSpaceAfterPunctuation.contains(beforeLast)
    }

    private static func needsTrailingSpace(text: String, after: String) -> Bool {
        guard let textLast = text.last, let afterFirst = after.first else { return false }
        guard !textLast.isWhitespace, !afterFirst.isWhitespace else { return false }
        guard !isCJK(textLast), !isCJK(afterFirst) else { return false }
        return afterFirst.isLetter || afterFirst.isNumber
    }

    private static func isCJK(_ character: Character) -> Bool {
        character.unicodeScalars.contains { scalar in
            switch scalar.value {
            case 0x3000...0x303F, // CJK Symbols and Punctuation
                0x3040...0x309F,  // Hiragana
                0x30A0...0x30FF,  // Katakana
                0x3100...0x312F,  // Bopomofo
                0x31F0...0x31FF,  // Katakana Phonetic Extensions
                0x3400...0x4DBF,  // CJK Unified Ideographs Extension A
                0x4E00...0x9FFF,  // CJK Unified Ideographs
                0xF900...0xFAFF,  // CJK Compatibility Ideographs
                0xFF00...0xFFEF,  // Halfwidth and Fullwidth Forms
                0x20000...0x323AF: // CJK Unified Ideographs Extensions B-G
                return true
            default:
                return false
            }
        }
    }
}
