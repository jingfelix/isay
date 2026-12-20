import Foundation

/// English abbreviations and numbers to words. The rules are those of the ZipVoice
/// text frontend, whose number words come from Python's `inflect`.
struct EnglishNormalizer {
    private static let abbreviations: [(Substitution, String)] = [
        ("mrs", "misess"), ("mr", "mister"), ("dr", "doctor"), ("st", "saint"),
        ("co", "company"), ("jr", "junior"), ("maj", "major"), ("gen", "general"),
        ("drs", "doctors"), ("rev", "reverend"), ("lt", "lieutenant"), ("hon", "honorable"),
        ("sgt", "sergeant"), ("capt", "captain"), ("esq", "esquire"), ("ltd", "limited"),
        ("col", "colonel"), ("ft", "fort"), ("etc", "et cetera"), ("btw", "by the way"),
    ].map { (Substitution(#"\b\#($0.0)\b"#, ignoringCase: true), $0.1) }

    private let groupedNumber = Substitution(#"([0-9][0-9\,]+[0-9])"#)
    private let pounds = Substitution(#"£([0-9\,]*[0-9]+)"#)
    private let dollars = Substitution(#"\$([0-9\.\,]*[0-9]+)"#)
    private let fraction = Substitution(#"([0-9]+)/([0-9]+)"#)
    private let decimal = Substitution(#"([0-9]+\.[0-9]+)"#)
    private let percent = Substitution(#"([0-9\.\,]*[0-9]+%)"#)
    private let ordinal = Substitution(#"[0-9]+(st|nd|rd|th)"#)
    private let number = Substitution(#"[0-9]+"#)
    private let expandsAbbreviations: Bool

    init(expandsAbbreviations: Bool = true) { self.expandsAbbreviations = expandsAbbreviations }

    /// Throws when a number is too large to read, like the original frontend.
    func normalize(_ text: String) throws -> String {
        var text = text
        for (expression, replacement) in expandsAbbreviations ? Self.abbreviations : [] {
            text = expression.replace(in: text) { _ in replacement }
        }
        var failure: Error?
        func words(_ body: () throws -> String) -> String {
            do { return try body() } catch {
                failure = error
                return ""
            }
        }
        text = groupedNumber.replace(in: text) { $0[1]!.replacingOccurrences(of: ",", with: "") }
        text = pounds.replace(in: text) { $0[1]! + " pounds" }
        text = dollars.replace(in: text) { groups in words { try Self.dollars(groups[1]!) } }
        text = fraction.replace(in: text) { groups in
            words { try Self.fraction(groups[1]!, groups[2]!) }
        }
        text = decimal.replace(in: text) { $0[1]!.replacingOccurrences(of: ".", with: " point ") }
        text = percent.replace(in: text) { $0[1]!.replacingOccurrences(of: "%", with: " percent ") }
        text = ordinal.replace(in: text) { groups in
            words { " " + NumberWords.ordinal(try NumberWords.cardinal(String(groups[0]!.dropLast(2)), and: true)) + " " }
        }
        text = number.replace(in: text) { groups in words { try Self.plainNumber(groups[0]!) } }
        if let failure { throw failure }
        return text
    }

    private static func dollars(_ amount: String) throws -> String {
        let parts = amount.split(separator: ".", omittingEmptySubsequences: false).map(String.init)
        guard parts.count <= 2 else { return " \(amount) dollars " }
        // Python's int() rejects the stray commas this pattern can still contain.
        guard parts.allSatisfy({ $0.allSatisfy(\.isNumber) }) else {
            throw IsayError("cannot read the amount \(amount)")
        }
        let whole = NumberWords.strippingZeros(parts[0])
        let cents = parts.count > 1 ? NumberWords.strippingZeros(parts[1]) : "0"
        let dollarText = "\(whole) \(whole == "1" ? "dollar" : "dollars")"
        let centText = "\(cents) \(cents == "1" ? "cent" : "cents")"
        switch (whole != "0", cents != "0") {
        case (true, true): return " \(dollarText), \(centText) "
        case (true, false): return " \(dollarText) "
        case (false, true): return " \(centText) "
        case (false, false): return " zero dollars "
        }
    }

    private static func fraction(_ numerator: String, _ denominator: String) throws -> String {
        let top = NumberWords.strippingZeros(numerator)
        let bottom = NumberWords.strippingZeros(denominator)
        switch (top, bottom) {
        case ("1", "2"): return " one half "
        case ("1", "4"): return " one quarter "
        case (_, "2"): return " \(try NumberWords.cardinal(top, and: true)) halves "
        case (_, "4"): return " \(try NumberWords.cardinal(top, and: true)) quarters "
        default:
            let words = NumberWords.ordinal(try NumberWords.cardinal(bottom, and: true))
            return " \(try NumberWords.cardinal(top, and: true)) \(words) "
        }
    }

    private static func plainNumber(_ text: String) throws -> String {
        let digits = NumberWords.strippingZeros(text)
        // Four-digit numbers in this range are read as years.
        guard digits.count == 4, let value = Int(digits), value > 1000, value < 3000 else {
            return " \(try NumberWords.cardinal(digits, and: false)) "
        }
        switch value {
        case 2000: return " two thousand "
        case 2001...2009: return " two thousand \(try NumberWords.cardinal(String(value % 100), and: true)) "
        case let value where value % 100 == 0:
            return " \(try NumberWords.cardinal(String(value / 100), and: true)) hundred "
        default: return " \(NumberWords.pair(value / 100)) \(NumberWords.pair(value % 100)) "
        }
    }
}

enum NumberWords {
    private static let units = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    ]
    private static let tens = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ]
    private static let scales = [
        "", " thousand", " million", " billion", " trillion", " quadrillion", " quintillion",
        " sextillion", " septillion", " octillion", " nonillion", " decillion",
    ]
    private static let irregularOrdinals = [
        ("ty", "tieth"), ("one", "first"), ("two", "second"), ("three", "third"),
        ("five", "fifth"), ("eight", "eighth"), ("nine", "ninth"), ("twelve", "twelfth"),
    ]

    static func strippingZeros(_ digits: String) -> String {
        let stripped = digits.drop { $0 == "0" }
        return stripped.isEmpty ? "0" : String(stripped)
    }

    private static func belowHundred(_ value: Int) -> String {
        if value < 20 { return units[value] }
        return tens[value / 10] + (value % 10 == 0 ? "" : "-" + units[value % 10])
    }

    /// Two digits of a year: 05 is "oh five" and 00 is "oh oh".
    static func pair(_ value: Int) -> String {
        if value >= 10 { return belowHundred(value) }
        return value == 0 ? "oh oh" : "oh " + units[value]
    }

    static func cardinal(_ text: String, and: Bool) throws -> String {
        let digits = strippingZeros(text).map { Int(String($0))! }
        if digits == [0] { return "zero" }
        guard digits.count <= scales.count * 3 else { throw IsayError("number out of range: \(text)") }
        var groups: [String] = []
        var end = digits.count
        for scale in scales {
            guard end > 0 else { break }
            let start = max(0, end - 3)
            let value = digits[start..<end].reduce(0) { $0 * 10 + $1 }
            end = start
            guard value > 0 else { continue }
            var words = belowHundred(value % 100)
            if value >= 100 {
                words = "\(units[value / 100]) hundred" + (words.isEmpty ? "" : (and ? " and " : " ") + words)
            }
            groups.append(words + scale)
        }
        groups.reverse()
        // "one thousand and one", but "one thousand, one hundred" and "one thousand, twenty-one".
        if groups.count > 1, let last = groups.last, !last.contains(" ") {
            groups.removeLast()
            return groups.joined(separator: ", ") + (and ? " and " : " ") + last
        }
        return groups.joined(separator: ", ")
    }

    static func ordinal(_ words: String) -> String {
        for (ending, replacement) in irregularOrdinals where words.hasSuffix(ending) {
            return words.dropLast(ending.count) + replacement
        }
        return words + "th"
    }
}
