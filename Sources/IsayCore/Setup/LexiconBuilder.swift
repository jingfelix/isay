import Foundation

/// Compiles the jieba and pypinyin source dictionaries into the file `Lexicon` maps.
enum LexiconBuilder {
    static func build(jiebaWords: URL, jiebaModel: URL, phrases: URL, characters: URL, to output: URL) throws {
        var sections: [Lexicon.Section: Data] = [:]
        var counts: [Lexicon.Section: Int] = [:]
        func set<T>(_ section: Lexicon.Section, _ values: [T]) {
            sections[section] = values.withUnsafeBytes { Data($0) }
            counts[section] = values.count
        }

        // Word frequencies. The total counts every line, as jieba does.
        var frequencies: [[UInt16]: UInt32] = [:]
        var total: UInt64 = 0
        for line in try String(contentsOf: jiebaWords, encoding: .utf8).split(separator: "\n") {
            let fields = line.split(separator: " ")
            guard fields.count >= 2, let frequency = UInt32(fields[1]) else {
                throw IsayError("invalid dictionary line: \(line)")
            }
            frequencies[try units(fields[0])] = frequency
            total += UInt64(frequency)
        }
        let words = frequencies.keys.sorted { $0.lexicographicallyPrecedes($1) }
        set(.wordOffsets, offsets(words))
        set(.wordUnits, words.flatMap { $0 })
        set(.wordFrequencies, words.map { frequencies[$0]! })
        set(.totalFrequency, [Double(total)])

        // Readings. Only the first, most common one of each character is used.
        var syllableIndices: [String: UInt16] = [:]
        var syllables: [Lexicon.Syllable] = []
        func index(_ reading: String) throws -> UInt16 {
            if let index = syllableIndices[reading] { return index }
            guard let index = UInt16(exactly: syllables.count) else { throw IsayError("too many syllables") }
            syllableIndices[reading] = index
            syllables.append(syllable(reading))
            return index
        }
        guard let phraseReadings = try json(phrases) as? [String: [[String]]],
            let characterReadings = try json(characters) as? [String: String]
        else { throw IsayError("the pinyin dictionaries have an unexpected format") }
        var phraseTable: [[UInt16]: [[String]]] = [:]
        for (phrase, readings) in phraseReadings { phraseTable[try units(phrase[...])] = readings }
        let sortedPhrases = phraseTable.keys.sorted { $0.lexicographicallyPrecedes($1) }
        set(.phraseOffsets, offsets(sortedPhrases))
        set(.phraseUnits, sortedPhrases.flatMap { $0 })
        set(
            .phraseSyllables,
            try sortedPhrases.flatMap { phrase -> [UInt16] in
                let readings = phraseTable[phrase]!
                guard readings.count == phrase.count, readings.allSatisfy({ !$0.isEmpty }) else {
                    throw IsayError("a phrase has the wrong number of readings")
                }
                return try readings.map { try index($0[0]) }
            })
        let codepoints = try characterReadings.map { key, value -> (UInt32, String) in
            guard let codepoint = UInt32(key), let first = value.split(separator: ",").first else {
                throw IsayError("invalid character entry \(key)")
            }
            return (codepoint, String(first))
        }.sorted { $0.0 < $1.0 }
        set(.hanCodepoints, codepoints.map(\.0))
        set(.hanSyllables, try codepoints.map { try index($0.1) })

        let bases = syllables.map { Array(String(scalars: $0.base).utf8) }
        set(.syllableOffsets, offsets(bases))
        set(.syllableBytes, bases.flatMap { $0 })
        set(.syllableTones, syllables.map(\.tone))

        let emissions = try emissionTables(jiebaModel)
        set(.emitOffsets, offsets(emissions))
        set(.emitUnits, emissions.flatMap { $0.map(\.0) })
        set(.emitProbabilities, emissions.flatMap { $0.map(\.1) })

        // Header: magic, then the offset and element count of every section.
        var header = Data()
        func append(_ value: UInt64) { withUnsafeBytes(of: value.littleEndian) { header.append(contentsOf: $0) } }
        append(Lexicon.magic)
        var body = Data()
        let headerCount = 8 + Lexicon.Section.allCases.count * 16
        for section in Lexicon.Section.allCases {
            append(UInt64(headerCount + body.count))
            append(UInt64(counts[section]!))
            body.append(sections[section]!)
            body.append(Data(count: (8 - body.count % 8) % 8))
        }
        try (header + body).write(to: output)
    }

    private static func offsets<T>(_ items: [[T]]) -> [UInt32] {
        var result: [UInt32] = [0]
        for item in items { result.append(result.last! + UInt32(item.count)) }
        return result
    }

    private static func units(_ text: Substring) throws -> [UInt16] {
        try text.unicodeScalars.map {
            guard let unit = UInt16(exactly: $0.value) else {
                throw IsayError("unsupported character in dictionary entry \(text)")
            }
            return unit
        }
    }

    private static func json(_ url: URL) throws -> Any {
        try JSONSerialization.jsonObject(with: Data(contentsOf: url))
    }

    /// Separate the tone mark from a reading: `lǜ` becomes `("lv", 4)`.
    static func syllable(_ reading: String) -> Lexicon.Syllable {
        var base: [Unicode.Scalar] = []
        var tone: UInt8 = 0
        for scalar in reading.decomposedStringWithCanonicalMapping.unicodeScalars {
            switch scalar.value {
            case 0x0304: tone = 1
            case 0x0301: tone = 2
            case 0x030C: tone = 3
            case 0x0300: tone = 4
            case 0x0308: base[base.count - 1] = "v"
            case 0x0302: base[base.count - 1] = "ê"
            default: base.append(scalar)
            }
        }
        return Lexicon.Syllable(base: base, tone: tone)
    }

    /// jieba ships its HMM emission table as a Python dictionary literal.
    private static func emissionTables(_ url: URL) throws -> [[(UInt16, Double)]] {
        let text = try String(contentsOf: url, encoding: .utf8)
        let expression = try NSRegularExpression(
            pattern: #"'([BEMS])': \{|'\\u([0-9a-f]{4})': (-?[0-9.e+-]+)"#)
        var tables: [String: [(UInt16, Double)]] = [:]
        var state = ""
        let source = text as NSString
        expression.enumerateMatches(in: text, range: NSRange(location: 0, length: source.length)) { match, _, _ in
            guard let match else { return }
            if match.range(at: 1).location != NSNotFound {
                state = source.substring(with: match.range(at: 1))
            } else if let unit = UInt16(source.substring(with: match.range(at: 2)), radix: 16),
                let probability = Double(source.substring(with: match.range(at: 3)))
            {
                tables[state, default: []].append((unit, probability))
            }
        }
        let result = ["B", "E", "M", "S"].map { (tables[$0] ?? []).sorted { $0.0 < $1.0 } }
        guard result.allSatisfy({ $0.count > 1000 }) else {
            throw IsayError("the segmentation model has an unexpected format")
        }
        return result
    }
}
