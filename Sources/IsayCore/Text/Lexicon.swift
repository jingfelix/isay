import Foundation

/// Read-only Chinese dictionaries, memory-mapped from one compact file.
///
/// jieba and pypinyin keep hundreds of thousands of strings in hash tables. Here
/// the words are sorted arrays in a mapped file, so lookups touch only the pages
/// they need and the kernel can drop those pages at any time.
final class Lexicon {
    /// Order of the sections in the file header.
    enum Section: Int, CaseIterable {
        case wordOffsets, wordUnits, wordFrequencies
        case phraseOffsets, phraseUnits, phraseSyllables
        case hanCodepoints, hanSyllables
        case syllableOffsets, syllableBytes, syllableTones
        case emitOffsets, emitUnits, emitProbabilities
        case totalFrequency
    }

    static let magic: UInt64 = 0x3158_454C_5941_5349  // "ISAYLEX1"

    /// A pinyin syllable without its tone mark, e.g. `("lv", 4)`. Tone 0 is neutral.
    struct Syllable: Equatable {
        var base: [Unicode.Scalar]
        var tone: UInt8
    }

    private let file: MappedFile
    private let words: SortedWords
    private let frequencies: UnsafeBufferPointer<UInt32>
    private let phrases: SortedWords
    private let phraseSyllables: UnsafeBufferPointer<UInt16>
    private let hanCodepoints: UnsafeBufferPointer<UInt32>
    private let hanSyllables: UnsafeBufferPointer<UInt16>
    private let emitOffsets: UnsafeBufferPointer<UInt32>
    private let emitUnits: UnsafeBufferPointer<UInt16>
    private let emitProbabilities: UnsafeBufferPointer<Double>
    private let syllables: [Syllable]
    let logTotal: Double

    init(url: URL) throws {
        let file = try MappedFile(url: url)
        self.file = file
        let headerSize = 8 + Section.allCases.count * 16
        guard file.count >= headerSize, file.load(UInt64.self, at: 0) == Self.magic else {
            throw IsayError("\(url.path) is not an isay lexicon; run `isay setup`")
        }
        func section<T>(_ section: Section, as type: T.Type) throws -> UnsafeBufferPointer<T> {
            let entry = 8 + section.rawValue * 16
            let offset = Int(file.load(UInt64.self, at: entry))
            let count = Int(file.load(UInt64.self, at: entry + 8))
            guard offset + count * MemoryLayout<T>.stride <= file.count else {
                throw IsayError("\(url.path) is truncated; run `isay setup --force`")
            }
            return UnsafeBufferPointer(
                start: (file.base + offset).assumingMemoryBound(to: T.self), count: count)
        }
        words = SortedWords(
            offsets: try section(.wordOffsets, as: UInt32.self),
            units: try section(.wordUnits, as: UInt16.self))
        frequencies = try section(.wordFrequencies, as: UInt32.self)
        phrases = SortedWords(
            offsets: try section(.phraseOffsets, as: UInt32.self),
            units: try section(.phraseUnits, as: UInt16.self))
        phraseSyllables = try section(.phraseSyllables, as: UInt16.self)
        hanCodepoints = try section(.hanCodepoints, as: UInt32.self)
        hanSyllables = try section(.hanSyllables, as: UInt16.self)
        emitOffsets = try section(.emitOffsets, as: UInt32.self)
        emitUnits = try section(.emitUnits, as: UInt16.self)
        emitProbabilities = try section(.emitProbabilities, as: Double.self)
        logTotal = log(try section(.totalFrequency, as: Double.self)[0])

        let offsets = try section(.syllableOffsets, as: UInt32.self)
        let bytes = try section(.syllableBytes, as: UInt8.self)
        let tones = try section(.syllableTones, as: UInt8.self)
        syllables = tones.indices.map { index in
            let range = Int(offsets[index])..<Int(offsets[index + 1])
            let base = String(decoding: UnsafeBufferPointer(rebasing: bytes[range]), as: UTF8.self)
            return Syllable(base: Array(base.unicodeScalars), tone: tones[index])
        }
    }

    // MARK: jieba word frequencies

    /// Lengths and frequencies of every dictionary word that starts at `start`.
    func words(in text: [Unicode.Scalar], at start: Int) -> [(length: Int, frequency: UInt32)] {
        var result: [(Int, UInt32)] = []
        var cursor = words.all
        for index in start..<text.count {
            guard let next = words.advance(cursor, by: text[index]) else { break }
            cursor = next
            if let word = words.exactMatch(cursor), frequencies[word] > 0 {
                result.append((cursor.depth, frequencies[word]))
            }
        }
        return result
    }

    func isWord(_ text: ArraySlice<Unicode.Scalar>) -> Bool {
        guard let word = words.find(text) else { return false }
        return frequencies[word] > 0
    }

    /// Log probability of a character in an HMM state (0…3 = B, E, M, S).
    func emission(state: Int, _ scalar: Unicode.Scalar) -> Double? {
        guard let unit = UInt16(exactly: scalar.value) else { return nil }
        var low = Int(emitOffsets[state])
        var high = Int(emitOffsets[state + 1])
        while low < high {
            let middle = (low + high) / 2
            if emitUnits[middle] < unit { low = middle + 1 } else { high = middle }
        }
        guard low < Int(emitOffsets[state + 1]), emitUnits[low] == unit else { return nil }
        return emitProbabilities[low]
    }

    // MARK: pypinyin readings

    func phraseReading(_ text: ArraySlice<Unicode.Scalar>) -> [Syllable]? {
        guard let phrase = phrases.find(text) else { return nil }
        return phrases.range(of: phrase).map { syllables[Int(phraseSyllables[$0])] }
    }

    func reading(of scalar: Unicode.Scalar) -> Syllable? {
        var low = 0
        var high = hanCodepoints.count
        while low < high {
            let middle = (low + high) / 2
            if hanCodepoints[middle] < scalar.value { low = middle + 1 } else { high = middle }
        }
        guard low < hanCodepoints.count, hanCodepoints[low] == scalar.value else { return nil }
        return syllables[Int(hanSyllables[low])]
    }

    /// Longest phrase starting at `start`, or 1 when no phrase matches.
    func longestPhrase(in text: ArraySlice<Unicode.Scalar>, at start: Int) -> Int {
        var best = 1
        var cursor = phrases.all
        for index in start..<text.endIndex {
            guard let next = phrases.advance(cursor, by: text[index]) else { break }
            cursor = next
            if phrases.exactMatch(cursor) != nil { best = cursor.depth }
        }
        return best
    }
}

/// Words sorted by UTF-16 unit, searched one character at a time like a trie.
private struct SortedWords {
    /// Words `low..<high` share their first `depth` characters.
    struct Cursor {
        var low: Int
        var high: Int
        var depth: Int
    }

    let offsets: UnsafeBufferPointer<UInt32>
    let units: UnsafeBufferPointer<UInt16>

    var all: Cursor { Cursor(low: 0, high: offsets.count - 1, depth: 0) }

    func range(of word: Int) -> Range<Int> { Int(offsets[word])..<Int(offsets[word + 1]) }

    func advance(_ cursor: Cursor, by scalar: Unicode.Scalar) -> Cursor? {
        // Every dictionary word is inside the basic multilingual plane.
        guard let unit = UInt16(exactly: scalar.value) else { return nil }
        let low = partition(cursor) { $0 < Int(unit) }
        let high = partition(Cursor(low: low, high: cursor.high, depth: cursor.depth)) {
            $0 <= Int(unit)
        }
        return low < high ? Cursor(low: low, high: high, depth: cursor.depth + 1) : nil
    }

    func exactMatch(_ cursor: Cursor) -> Int? {
        range(of: cursor.low).count == cursor.depth ? cursor.low : nil
    }

    func find(_ text: ArraySlice<Unicode.Scalar>) -> Int? {
        var cursor = all
        for scalar in text {
            guard let next = advance(cursor, by: scalar) else { return nil }
            cursor = next
        }
        return cursor.depth > 0 ? exactMatch(cursor) : nil
    }

    private func partition(_ cursor: Cursor, where isBefore: (Int) -> Bool) -> Int {
        var low = cursor.low
        var high = cursor.high
        while low < high {
            let middle = (low + high) / 2
            let range = self.range(of: middle)
            // A word that ends here sorts before every longer word.
            let unit = cursor.depth < range.count ? Int(units[range.lowerBound + cursor.depth]) : -1
            if isBefore(unit) { low = middle + 1 } else { high = middle }
        }
        return low
    }
}
