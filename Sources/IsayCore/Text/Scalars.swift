import Foundation

// The original text frontend is Python, which works on code points rather than
// grapheme clusters. Using Unicode scalars keeps indices and lengths identical.

extension Unicode.Scalar {
    var isASCIILetter: Bool { ("a"..."z").contains(self) || ("A"..."Z").contains(self) }

    var isDecimalDigit: Bool { properties.generalCategory == .decimalNumber }

    /// Python's `str.isalpha`.
    var isLetter: Bool {
        switch properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return true
        default:
            return false
        }
    }

    /// Characters pypinyin treats as Han.
    var isHan: Bool {
        switch value {
        case 0x3007, 0xE815...0xE864, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF,
            0x20000...0x2A6DF, 0x2A703...0x2B73F, 0x2B740...0x2B81D, 0x2B825...0x2BF6E,
            0x2C029...0x2CE93, 0x2D016, 0x2D11B...0x2EBD9, 0x2F80A...0x2FA1F,
            0x30000...0x3134A, 0x31350...0x32389:
            return true
        default:
            return false
        }
    }
}

extension String {
    init(scalars: some Sequence<Unicode.Scalar>) {
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars)
        self.init(view)
    }
}

extension ArraySlice {
    /// Split into maximal runs of elements with the same predicate result.
    func runs(where predicate: (Element) -> Bool) -> [(ArraySlice<Element>, Bool)] {
        var result: [(ArraySlice<Element>, Bool)] = []
        var start = startIndex
        while start < endIndex {
            let kind = predicate(self[start])
            var end = start + 1
            while end < endIndex, predicate(self[end]) == kind { end += 1 }
            result.append((self[start..<end], kind))
            start = end
        }
        return result
    }
}

/// Regular-expression replacement with Python's `re.sub(pattern, function, text)` shape.
struct Substitution {
    private let expression: NSRegularExpression

    init(_ pattern: String, ignoringCase: Bool = false) {
        // Patterns are literals in this module, so a failure is a programming error.
        expression = try! NSRegularExpression(
            pattern: pattern, options: ignoringCase ? [.caseInsensitive] : [])
    }

    /// `groups[0]` is the whole match; a group that did not take part is nil.
    func replace(in text: String, _ transform: (_ groups: [String?]) -> String) -> String {
        let source = text as NSString
        let matches = expression.matches(
            in: text, range: NSRange(location: 0, length: source.length))
        guard !matches.isEmpty else { return text }
        var result = ""
        var position = 0
        for match in matches where match.range.length > 0 {
            result += source.substring(
                with: NSRange(location: position, length: match.range.location - position))
            result += transform(
                (0..<match.numberOfRanges).map { index in
                    let range = match.range(at: index)
                    return range.location == NSNotFound ? nil : source.substring(with: range)
                })
            position = match.range.location + match.range.length
        }
        return result + source.substring(from: position)
    }
}
