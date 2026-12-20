import Foundation

// The original text frontend is Python, which works on code points rather than
// grapheme clusters. Using Unicode scalars keeps indices and lengths identical.

extension Unicode.Scalar {
    var isASCIILetter: Bool { ("a"..."z").contains(self) || ("A"..."Z").contains(self) }

    /// Python's `str.isalpha`.
    var isLetter: Bool {
        switch properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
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
