import Foundation

/// Pinyin for segmented words, matching pypinyin 0.55's
/// `lazy_pinyin(words, style=TONE3, tone_sandhi=True, neutral_tone_with_five=True)`.
struct PinyinConverter {
    let lexicon: Lexicon

    /// Tone-3 style readings such as `zhong1`. Anything else passes through unchanged.
    func convert(_ words: [ArraySlice<Unicode.Scalar>]) -> [[Unicode.Scalar]] {
        var result: [[Unicode.Scalar]] = []
        for word in words {
            if word.allSatisfy(\.isHan) {
                appendReadings(of: word, to: &result)
                continue
            }
            for (run, isHan) in word.runs(where: \.isHan) {
                guard isHan else {
                    result.append(Array(run))
                    continue
                }
                var start = run.startIndex
                while start < run.endIndex {
                    let end = start + lexicon.longestPhrase(in: run, at: start)
                    appendReadings(of: run[start..<end], to: &result)
                    start = end
                }
            }
        }
        return result
    }

    private func appendReadings(of word: ArraySlice<Unicode.Scalar>, to result: inout [[Unicode.Scalar]]) {
        var syllables =
            lexicon.phraseReading(word)
            ?? word.map { lexicon.reading(of: $0) ?? Lexicon.Syllable(base: [$0], tone: 0) }
        Self.applyThirdToneSandhi(&syllables)
        Self.applySandhi(to: "不", finalTone: 4, in: Array(word), &syllables)
        Self.applySandhi(to: "一", finalTone: 1, in: Array(word), &syllables)
        for syllable in syllables {
            let tone = syllable.tone == 0 ? 5 : syllable.tone
            result.append(syllable.base + [Unicode.Scalar(UInt8(ascii: "0") + tone)])
        }
    }

    /// Of consecutive third tones, all but the last become second tones.
    ///
    /// This follows pypinyin literally: the run is counted at the end of the word,
    /// but the change starts from the word's first third tone.
    static func applyThirdToneSandhi(_ syllables: inout [Lexicon.Syllable]) {
        let run = syllables.reversed().prefix { $0.tone == 3 }.count
        guard run >= 2 else { return }
        var remaining = run - 1
        for index in syllables.indices where syllables[index].tone == 3 && remaining > 0 {
            syllables[index].tone = 2
            remaining -= 1
        }
    }

    /// 不 and 一 take the second tone before a fourth tone and the fourth tone elsewhere.
    private static func applySandhi(
        to character: Unicode.Scalar, finalTone: UInt8, in word: [Unicode.Scalar],
        _ syllables: inout [Lexicon.Syllable]
    ) {
        for index in word.indices where word[index] == character && syllables[index].tone != 0 {
            if index == word.count - 1 {
                syllables[index].tone = finalTone
            } else if syllables[index + 1].tone != 4 {
                syllables[index].tone = 4
            } else if syllables[index].tone == 4 {
                syllables[index].tone = 2
            }
        }
    }

    private static let initials = [
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
        "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
    ].map { Array($0.unicodeScalars) }

    /// Split `zhong1` into the model's tokens `zh0` and `ong1`.
    ///
    /// Returns nil unless the text is letters followed by a tone digit from 1 to 5.
    static func tokens(forToneNumbered text: [Unicode.Scalar]) -> [String]? {
        guard text.count >= 2, let tone = text.last, ("1"..."5").contains(tone),
            text.dropLast().allSatisfy(\.isLetter)
        else { return nil }
        let base = text.dropLast().map { $0 == "ü" ? "v" : $0 }
        let initial = initials.first { base.starts(with: $0) } ?? []
        let final = base.count > initial.count ? Array(base.dropFirst(initial.count)) : base
        var result: [String] = []
        if !initial.isEmpty { result.append(String(scalars: initial) + "0") }
        result.append(String(scalars: final) + String(tone))
        return result
    }
}
