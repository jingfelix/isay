import Foundation

/// Mixed Chinese and English text to ZipVoice token IDs (the upstream EmiliaTokenizer).
public final class Tokenizer {
    private enum Language { case chinese, english, pinyin, tag, other }

    private static let punctuation: [(String, String)] = [
        ("，", ","), ("。", "."), ("！", "!"), ("？", "?"), ("；", ";"), ("：", ":"), ("、", ","),
        ("‘", "'"), ("“", "\""), ("”", "\""), ("’", "'"), ("⋯", "…"), ("···", "…"), ("・・・", "…"),
        ("...", "…"),
    ]

    private let identifiers: [String: Int32]
    package let padding: Int32
    private let segmenter: WordSegmenter
    private let pinyin: PinyinConverter
    private let chineseNumbers = ChineseNumberNormalizer()
    private let english = EnglishNormalizer()
    private let phonemizer: EnglishPhonemizer

    public init(tokens: URL, lexicon: URL, espeakData: URL) throws {
        var identifiers: [String: Int32] = [:]
        for line in try String(contentsOf: tokens, encoding: .utf8).split(separator: "\n") {
            let fields = line.split(separator: "\t", omittingEmptySubsequences: false)
            guard fields.count == 2, let identifier = Int32(fields[1]) else {
                throw IsayError("invalid line in \(tokens.path): \(line)")
            }
            identifiers[String(fields[0])] = identifier
        }
        guard let padding = identifiers["_"] else { throw IsayError("\(tokens.path) has no padding token") }
        self.identifiers = identifiers
        self.padding = padding
        let lexicon = try Lexicon(url: lexicon)
        segmenter = WordSegmenter(lexicon: lexicon)
        pinyin = PinyinConverter(lexicon: lexicon)
        phonemizer = EnglishPhonemizer(dataDirectory: espeakData)
    }

    /// Symbols outside the model's vocabulary are skipped.
    public func encode(_ text: String) -> [Int32] {
        symbols(for: text).compactMap { identifiers[$0] }
    }

    package func symbols(for text: String) -> [String] {
        var text = text
        for (from, to) in Self.punctuation { text = text.replacingOccurrences(of: from, with: to, options: .literal) }
        return segments(of: Array(text.unicodeScalars)).flatMap { segment, language -> [String] in
            switch language {
            case .chinese: return chineseSymbols(segment)
            case .english: return englishSymbols(segment)
            case .pinyin: return PinyinConverter.tokens(forToneNumbered: Self.trimmingBrackets(segment)) ?? []
            case .tag: return [String(scalars: segment)]
            case .other: return []
            }
        }
    }

    private func chineseSymbols(_ text: [Unicode.Scalar]) -> [String] {
        let normalized = Array(chineseNumbers.normalize(String(scalars: text)).unicodeScalars)
        return pinyin.convert(segmenter.cut(normalized)).flatMap {
            PinyinConverter.tokens(forToneNumbered: $0) ?? [String(scalars: $0)]
        }
    }

    private func englishSymbols(_ text: [Unicode.Scalar]) -> [String] {
        do {
            return try phonemizer.phonemes(for: try english.normalize(String(scalars: text))).map { String($0) }
        } catch {
            FileHandle.standardError.write(Data("isay: skipped \"\(String(scalars: text))\": \(error)\n".utf8))
            return []
        }
    }

    // MARK: Language segments

    /// Group text by language; neutral characters join the segment around them.
    private func segments(of text: [Unicode.Scalar]) -> [([Unicode.Scalar], Language)] {
        var segments: [([Unicode.Scalar], Language)] = []
        for part in Self.parts(of: text) {
            let language = Self.language(of: part)
            if let (current, currentLanguage) = segments.last,
                currentLanguage == .other || language == currentLanguage || language == .other
            {
                let merged = currentLanguage == .other ? language : currentLanguage
                segments[segments.count - 1] = (current + part, merged)
            } else {
                segments.append((Array(part), language))
            }
        }
        // Pull <pinyin> and [tag] parts back out of their segments.
        return segments.flatMap { segment, language -> [([Unicode.Scalar], Language)] in
            var result: [([Unicode.Scalar], Language)] = []
            var plain: [Unicode.Scalar] = []
            for part in Self.parts(of: segment) {
                guard part.count > 1 else {
                    plain += part
                    continue
                }
                if !plain.isEmpty { result.append((plain, language)) }
                plain = []
                switch (part.first, part.last) {
                case ("<", ">"): result.append((Array(part), .pinyin))
                case ("[", "]"): result.append((Array(part), .tag))
                default: result.append((Array(part), language))
                }
            }
            if !plain.isEmpty { result.append((plain, language)) }
            return result
        }
    }

    /// Single characters, or whole bracketed strings. Newlines outside brackets are dropped.
    private static func parts(of text: [Unicode.Scalar]) -> [ArraySlice<Unicode.Scalar>] {
        var result: [ArraySlice<Unicode.Scalar>] = []
        var index = 0
        while index < text.count {
            var end = index + 1
            if text[index] == "<" || text[index] == "[" {
                let close = text[end...].firstIndex { $0 == ">" || $0 == "]" || $0 == "\n" }
                if let close, text[close] != "\n" { end = close + 1 }
            }
            if text[index] != "\n" { result.append(text[index..<end]) }
            index = end
        }
        return result
    }

    private static func language(of part: ArraySlice<Unicode.Scalar>) -> Language {
        if part.count > 1 { return part.first == "<" && part.last == ">" ? .chinese : .other }
        let scalar = part.first!
        if (0x4E00...0x9FA5).contains(scalar.value) { return .chinese }
        return scalar.isASCIILetter ? .english : .other
    }

    private static func trimmingBrackets(_ text: [Unicode.Scalar]) -> [Unicode.Scalar] {
        Array(text.drop { $0 == "<" }.reversed().drop { $0 == ">" }.reversed())
    }
}
