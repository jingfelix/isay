import CEspeak
import Foundation

/// English text to IPA through espeak-ng, matching `piper_phonemize.phonemize_espeak`.
final class EnglishPhonemizer {
    private static let voice = "en-us"
    /// Clause terminator (low 20 bits) to the punctuation tokens that follow the clause.
    private static let punctuation: [Int32: [Unicode.Scalar]] = [
        0x80000 | 40: ["."],
        0x80000 | 0x2000 | 40: ["?"],
        0x80000 | 0x3000 | 45: ["!"],
        0x40000 | 0x1000 | 20: [",", " "],
        0x40000 | 30: [":", " "],
        0x40000 | 0x1000 | 30: [";", " "],
    ]

    private let dataDirectory: URL
    private var isInitialized = false

    init(dataDirectory: URL) { self.dataDirectory = dataDirectory }

    func phonemes(for text: String) throws -> [Unicode.Scalar] {
        // Chinese-only requests never pay for loading espeak-ng.
        if !isInitialized {
            guard isay_espeak_initialize(dataDirectory.path) == 0 else {
                throw IsayError("cannot load espeak-ng data from \(dataDirectory.path)")
            }
            isInitialized = true
        }
        guard isay_espeak_set_voice(Self.voice) == 0 else {
            throw IsayError("espeak-ng has no \(Self.voice) voice")
        }
        var result: [Unicode.Scalar] = []
        text.withCString { start in
            var position: UnsafePointer<CChar>? = start
            while position != nil {
                var terminator: Int32 = 0
                guard let clause = isay_espeak_next_clause(&position, &terminator) else { break }
                var isLanguageFlag = false  // espeak marks foreign words, e.g. "(de)".
                for scalar in String(cString: clause).decomposedStringWithCanonicalMapping.unicodeScalars {
                    if isLanguageFlag {
                        isLanguageFlag = scalar != ")"
                    } else if scalar == "(" {
                        isLanguageFlag = true
                    } else {
                        result.append(scalar)
                    }
                }
                result += Self.punctuation[terminator & 0xFFFFF] ?? []
            }
        }
        return result
    }
}
