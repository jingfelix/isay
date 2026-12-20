import Foundation

/// The available models.
public enum VoiceModelName: String, Codable, CaseIterable {
    case zipvoice
    case m5

    static let list = allCases.map(\.rawValue).joined(separator: " or ")
}

/// Stops the work when the request is cancelled or the GPU reports an error.
typealias Checkpoint = () throws -> Void

/// A loaded model.
protocol VoiceModel: AnyObject {
    /// Prepares the reference voice and divides the text. Every returned function
    /// generates one part of the speech as 24 kHz samples, in order.
    func parts(
        of request: GenerationRequest, recording: WAVReader, progress: @escaping (String) -> Void,
        checkpoint: @escaping Checkpoint
    ) throws -> [() throws -> [Float]]
}

/// Division of long texts into parts that are generated one after another.
enum Passages {
    /// Split after sentence punctuation, joining sentences shorter than `minimumCount`.
    static func split(_ text: String, minimumCount: Int) -> [String] {
        let terminators = Set("。！？!?；;.\n".unicodeScalars)
        var chunks: [String] = []
        var pending: [Unicode.Scalar] = []
        let scalars = Array(text.unicodeScalars)
        for index in scalars.indices {
            pending.append(scalars[index])
            let isBoundary =
                terminators.contains(scalars[index])
                && (index + 1 == scalars.count || !terminators.contains(scalars[index + 1]))
            let trimmed = String(scalars: pending).trimmingCharacters(in: .whitespacesAndNewlines)
            if isBoundary, trimmed.unicodeScalars.count >= minimumCount {
                chunks.append(trimmed)
                pending = []
            }
        }
        let rest = String(scalars: pending).trimmingCharacters(in: .whitespacesAndNewlines)
        if !rest.isEmpty {
            if chunks.isEmpty { chunks.append(rest) } else { chunks[chunks.count - 1] += rest }
        }
        return chunks
    }

    /// Tokens for a sentence, usually in just one list.
    ///
    /// A sentence that does not fit in one pass is divided at the pause or, failing
    /// that, the space nearest its middle.
    static func divide(
        _ text: String, encode: (String) -> [Int32], fits: ([Int32]) -> Bool
    ) -> [[Int32]] {
        let tokens = encode(text)
        if tokens.isEmpty { return [] }
        if fits(tokens) { return [tokens] }
        let scalars = Array(text.unicodeScalars)
        for separators in ["，、：,:…—", " "] {
            let positions = scalars.indices.dropLast().filter { separators.unicodeScalars.contains(scalars[$0]) }
            if let middle = positions.min(by: { abs($0 - scalars.count / 2) < abs($1 - scalars.count / 2) }) {
                return divide(String(scalars: scalars[...middle]), encode: encode, fits: fits)
                    + divide(String(scalars: scalars[(middle + 1)...]), encode: encode, fits: fits)
            }
        }
        return [tokens]
    }
}
