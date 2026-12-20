import Foundation

/// Arabic numerals to spoken Chinese, matching `cn2an.transform(text, "an2cn")`.
struct ChineseNumberNormalizer {
    private static let digits = Array("零一二三四五六七八九")
    private static let units = [
        "", "十", "百", "千", "万", "十", "百", "千", "亿", "十", "百", "千", "万", "十", "百", "千",
    ]
    private static let measureWords =
        "斤|克|千克|公斤|吨|米|厘米|毫米|公里|升|毫升|元|角|分|个|只|条|张|块|瓶|杯|份|本|"
        + "辆|台|匹|头|位|亩|小时|分钟|秒|天|半"

    private let range = Substitution(#"\d+(\.\d+)?-\d+(\.\d+)?(?=("# + measureWords + "))")
    private let date = Substitution(#"(\d{2,4}年)?(\d{1,2}月)?(\d{1,2}日)?"#)
    private let year = Substitution(#"\d+(?=年)"#)
    private let integer = Substitution(#"\d+"#)
    private let fraction = Substitution(#"\d+/\d+"#)
    private let percent = Substitution(#"-?(\d+\.)?\d+%"#)
    private let celsius = Substitution(#"\d+℃"#)
    private let number = Substitution(#"-?(\d+\.)?\d+"#)
    private let redundantZero = Substitution("([万亿])零([一二三四五六七八九]千)")

    func normalize(_ text: String) -> String {
        var text = range.replace(in: text) { groups in
            let ends = groups[0]!.split(separator: "-").map { spoken(String($0)) }
            guard ends.count == 2, let start = ends[0], let end = ends[1] else { return groups[0]! }
            return "\(start)到\(end)"
        }
        text = date.replace(in: text) { groups in
            let years = year.replace(in: groups[0]!) { digitByDigit($0[0]!) ?? $0[0]! }
            return integer.replace(in: years) { spoken($0[0]!) ?? $0[0]! }
        }
        text = fraction.replace(in: text) { groups in
            let parts = groups[0]!.split(separator: "/").map { spoken(String($0)) }
            guard let numerator = parts[0], let denominator = parts[1] else { return groups[0]! }
            return "\(denominator)分之\(numerator)"
        }
        text = percent.replace(in: text) { groups in
            spoken(String(groups[0]!.dropLast())).map { "百分之" + $0 } ?? groups[0]!
        }
        text = celsius.replace(in: text) { groups in
            spoken(String(groups[0]!.dropLast())).map { $0 + "摄氏度" } ?? groups[0]!
        }
        return number.replace(in: text) { spoken($0[0]!) ?? $0[0]! }
    }

    private func digitByDigit(_ text: String) -> String? {
        let values = text.map(Self.value)
        guard values.allSatisfy({ $0 != nil }) else { return nil }
        return String(values.map { Self.digits[$0!] })
    }

    /// Returns nil for numbers cn2an rejects, which then stay as they were written.
    private func spoken(_ text: String) -> String? {
        let negative = text.hasPrefix("-")
        let parts = (negative ? text.dropFirst() : text[...])
            .split(separator: ".", omittingEmptySubsequences: false)
        guard let whole = spokenInteger(parts[0]) else { return nil }
        var result = (negative ? "负" : "") + whole
        if parts.count == 2 {
            guard let decimals = digitByDigit(String(parts[1].prefix(16))) else { return nil }
            result += "点" + decimals
        }
        return result
    }

    private func spokenInteger(_ text: Substring) -> String? {
        var values: [Int] = []
        for character in text {
            guard let value = Self.value(character) else { return nil }
            if !values.isEmpty || value != 0 { values.append(value) }
        }
        if values.isEmpty { return "零" }
        guard values.count <= Self.units.count else { return nil }

        var result = ""
        for (index, value) in values.enumerated() {
            let place = values.count - index - 1
            if value != 0 {
                result += String(Self.digits[value]) + Self.units[place]
            } else {
                if place % 4 == 0 { result += "零" + Self.units[place] }
                if index > 0, result.last != "零" { result += "零" }
            }
        }
        for (pattern, replacement) in [("零零", "零"), ("零万", "万"), ("零亿", "亿"), ("亿万", "亿")] {
            result = result.replacingOccurrences(of: pattern, with: replacement)
        }
        result = result.trimmingCharacters(in: CharacterSet(charactersIn: "零"))
        result = redundantZero.replace(in: result) { $0[1]! + $0[2]! }
        return result.hasPrefix("一十") ? String(result.dropFirst()) : result
    }

    /// ASCII and full-width digits.
    private static func value(_ character: Character) -> Int? {
        guard let scalar = character.unicodeScalars.first else { return nil }
        switch scalar.value {
        case 0x30...0x39: return Int(scalar.value - 0x30)
        case 0xFF10...0xFF19: return Int(scalar.value - 0xFF10)
        default: return nil
        }
    }
}
