import Foundation

/// ZipVoice's tokens for pinyin syllables.
enum PinyinTokens {
    private static let initials = [
        "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
        "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
    ].map { Array($0.unicodeScalars) }

    /// Split `zhong1` into `zh0` and `ong1`.
    ///
    /// Returns nil unless the text is letters followed by a tone digit from 1 to 5.
    static func split(_ text: [Unicode.Scalar]) -> [String]? {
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
