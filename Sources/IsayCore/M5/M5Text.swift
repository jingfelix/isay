import ChineseNumbers
import Foundation
import NaturalLanguage

/// Text preparation for M5, which reads plain text instead of phonemes.
package struct M5Text {
    /// The languages of the model, by the names used in training.
    package enum Language: String {
        case chinese = "Chinese"
        case english = "English"
        case german = "German"
        case french = "French"
        case japanese = "Japanese"
        case korean = "Korean"

        /// Characters decide where they can; only languages in Latin script need a guess.
        package init(of text: String) {
            var hasHan = false
            for scalar in text.unicodeScalars {
                switch scalar.value {
                case 0x3041...0x30FA, 0x31F0...0x31FF:
                    self = .japanese
                    return
                case 0x1100...0x11FF, 0x3131...0x318E, 0xAC00...0xD7A3:
                    self = .korean
                    return
                case 0x3400...0x4DBF, 0x4E00...0x9FFF, 0x20000...0x323AF: hasHan = true
                default: break
                }
            }
            if hasHan {
                self = .chinese
                return
            }
            let recognizer = NLLanguageRecognizer()
            recognizer.languageConstraints = [.english, .german, .french]
            recognizer.processString(text)
            switch recognizer.dominantLanguage {
            case .german: self = .german
            case .french: self = .french
            default: self = .english
            }
        }
    }

    private let tokenizer: BytePairTokenizer
    private let chineseNumbers = ChineseNumberNormalizer()
    private let englishNumbers = EnglishNormalizer(expandsAbbreviations: false)
    private let pinyin = try! NSRegularExpression(pattern: "<([A-Za-zü]+[1-5])>")
    private let spaces = Substitution(#"[ \t]+"#)
    private let spacesBeforePunctuation = Substitution(#" +([,.!?;:])"#)

    package init(tokenizer: BytePairTokenizer) { self.tokenizer = tokenizer }

    /// Numbers to words in Chinese and English. Other languages stay as they are.
    package func normalize(_ text: String, _ language: Language) -> String {
        switch language {
        case .chinese:
            return chineseNumbers.normalize(text)
        case .english:
            guard let words = try? englishNumbers.normalize(text) else { return text }
            return spacesBeforePunctuation.replace(in: spaces.replace(in: words) { _ in " " }) { $0[1]! }
        case .german, .french, .japanese, .korean:
            return text
        }
    }

    /// Tokens for `text` between the markers that describe how to speak it.
    package func encode(_ text: String, _ language: Language) -> [Int32] {
        func marked(_ name: String, _ end: String, _ value: String = "") -> [Int32] {
            [tokenizer.special("<|\(name)|>")!] + tokenizer.encode(value) + [tokenizer.special("<|\(end)|>")!]
        }
        return [tokenizer.special("<|begin_of_text|>")!]
            + marked("caption_begin", "caption_end")
            + marked("accent_begin", "accent_end")
            + marked("speaker_start", "speaker_end", "None")
            + marked("lang_begin", "lang_end", language.rawValue)
            + spoken(text)
            + [tokenizer.special("<|end_of_text|>")!]
    }

    /// Plain text in which `<zhong4>` stands for a Chinese syllable.
    private func spoken(_ text: String) -> [Int32] {
        let source = text as NSString
        var (tokens, position): ([Int32], Int) = ([], 0)
        for match in pinyin.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            guard let syllable = syllable(source.substring(with: match.range(at: 1))) else { continue }
            let plain = NSRange(location: position, length: match.range.location - position)
            tokens += tokenizer.encode(source.substring(with: plain)) + [syllable]
            position = match.range.location + match.range.length
        }
        return tokens + tokenizer.encode(source.substring(from: position))
    }

    /// The vocabulary writes ü as V, also in syllables such as ju where pinyin omits the dots.
    private func syllable(_ pinyin: String) -> Int32? {
        let name = pinyin.uppercased().replacingOccurrences(of: "Ü", with: "V")
        if let token = tokenizer.special(name) { return token }
        guard let first = name.first, "JQXY".contains(first), name.dropFirst().first == "U" else { return nil }
        return tokenizer.special("\(first)V\(name.dropFirst(2))")
    }
}
