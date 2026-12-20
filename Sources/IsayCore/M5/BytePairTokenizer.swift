import Foundation

/// The Llama 3 byte-pair tokenizer, reading its vocabulary from a small mapped file.
///
/// In this vocabulary a token that can be merged earlier always has a smaller number,
/// so the numbers alone give the merge order.
package struct BytePairTokenizer {
    private static let magic: UInt64 = 0x3130_4550_4259_5349  // "ISYBPE01"
    private static let pattern =
        #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    private let file: MappedFile
    private let count: Int
    private let expression = try! NSRegularExpression(pattern: pattern)
    /// Tokens such as `<|lang_begin|>`, which text can never produce by itself.
    private let special: [String: Int32]

    package init(url: URL) throws {
        let file = try MappedFile(url: url)
        let invalid = IsayError("\(url.path) is not a valid vocabulary; run `isay setup --force`")
        guard file.count > 24, file.load(UInt64.self, at: 0) == Self.magic else { throw invalid }
        let count = Int(file.load(UInt32.self, at: 8))
        let specialStart = Int(file.load(UInt32.self, at: 12))
        guard 16 + count * 8 + 4 <= specialStart, specialStart < file.count,
            let special = try? JSONDecoder().decode(
                [String: Int32].self, from: Data(bytes: file.base + specialStart, count: file.count - specialStart))
        else { throw invalid }
        (self.file, self.count, self.special) = (file, count, special)
    }

    func special(_ name: String) -> Int32? { special[name] }

    package func encode(_ text: String) -> [Int32] {
        let source = text as NSString
        return expression.matches(in: text, range: NSRange(location: 0, length: source.length)).flatMap {
            encode(piece: Array(source.substring(with: $0.range).utf8)[...])
        }
    }

    private func encode(piece: ArraySlice<UInt8>) -> [Int32] {
        if let whole = identifier(of: piece) { return [whole] }
        // Start from single bytes and keep joining the neighbours with the smallest number.
        var bounds = Array(piece.startIndex...piece.endIndex)
        func joined(_ index: Int) -> Int32 {
            index + 2 < bounds.count ? identifier(of: piece[bounds[index]..<bounds[index + 2]]) ?? .max : .max
        }
        var candidates = bounds.indices.map(joined)
        while let best = candidates.indices.min(by: { candidates[$0] < candidates[$1] }),
            candidates[best] != .max
        {
            bounds.remove(at: best + 1)
            candidates.remove(at: best + 1)
            candidates[best] = joined(best)
            if best > 0 { candidates[best - 1] = joined(best - 1) }
        }
        return (0..<(bounds.count - 1)).map { identifier(of: piece[bounds[$0]..<bounds[$0 + 1]])! }
    }

    /// Binary search in the sorted vocabulary.
    private func identifier(of bytes: ArraySlice<UInt8>) -> Int32? {
        let offsets = 16 + count * 4
        let strings = offsets + (count + 1) * 4
        return bytes.withUnsafeBytes { wanted -> Int32? in
            var (low, high) = (0, count)
            while low < high {
                let middle = (low + high) / 2
                let start = Int(file.load(UInt32.self, at: offsets + middle * 4))
                let length = Int(file.load(UInt32.self, at: offsets + middle * 4 + 4)) - start
                let order = memcmp(file.base + strings + start, wanted.baseAddress!, min(length, wanted.count))
                if order == 0, length == wanted.count { return file.load(Int32.self, at: 16 + middle * 4) }
                if order < 0 || order == 0 && length < wanted.count { low = middle + 1 } else { high = middle }
            }
            return nil
        }
    }

    /// How `tokenizer.json` writes each byte: bytes that are not printable characters
    /// become characters from U+0100 on.
    private static let characters: [Unicode.Scalar] = {
        var next: UInt32 = 256
        return (UInt8.min...UInt8.max).map { byte in
            if (33...126).contains(byte) || (161...172).contains(byte) || byte >= 174 {
                return Unicode.Scalar(byte)
            }
            defer { next += 1 }
            return Unicode.Scalar(next)!
        }
    }()

    static func written(_ bytes: [UInt8]) -> String { String(scalars: bytes.map { characters[Int($0)] }) }

    /// Converts a Hugging Face `tokenizer.json` into the file that this type maps.
    static func convert(_ json: URL, to output: URL) throws {
        struct Source: Decodable {
            struct Model: Decodable { let vocab: [String: Int32] }
            struct Added: Decodable {
                let id: Int32
                let content: String
            }
            let model: Model
            let added_tokens: [Added]
        }
        let source = try JSONDecoder().decode(Source.self, from: Data(contentsOf: json))
        let bytes = Dictionary(uniqueKeysWithValues: characters.enumerated().map { ($1, UInt8($0)) })
        let tokens = try source.model.vocab.map { text, identifier -> ([UInt8], Int32) in
            let token = text.unicodeScalars.compactMap { bytes[$0] }
            guard token.count == text.unicodeScalars.count, !token.isEmpty else {
                throw IsayError("\(json.path) is not a byte-level vocabulary")
            }
            return (token, identifier)
        }.sorted { $0.0.lexicographicallyPrecedes($1.0) }
        guard Set(tokens.map(\.0).filter { $0.count == 1 }).count == 256 else {
            throw IsayError("\(json.path) does not cover every byte")
        }

        var data = Data()
        func append<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        let byteCount = tokens.reduce(0) { $0 + $1.0.count }
        append(magic)
        append(UInt32(tokens.count))
        append(UInt32(16 + tokens.count * 8 + 4 + byteCount))
        for token in tokens { append(token.1) }
        var offset: UInt32 = 0
        for token in tokens {
            append(offset)
            offset += UInt32(token.0.count)
        }
        append(offset)
        for token in tokens { data.append(contentsOf: token.0) }
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        data += try encoder.encode(
            Dictionary(uniqueKeysWithValues: source.added_tokens.map { ($0.content, $0.id) }))
        try data.write(to: output)
    }
}
