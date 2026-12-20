import Foundation

/// Chinese word segmentation, matching `jieba.cut` 0.42.1 in its default mode:
/// the most probable path through the dictionary, then an HMM for unknown words.
struct WordSegmenter {
    let lexicon: Lexicon

    func cut(_ text: [Unicode.Scalar]) -> [ArraySlice<Unicode.Scalar>] {
        var result: [ArraySlice<Unicode.Scalar>] = []
        for (block, isWordBlock) in text[...].runs(where: Self.isWordCharacter) {
            if isWordBlock {
                cutBlock(Array(block), into: &result)
                continue
            }
            var index = block.startIndex
            while index < block.endIndex {
                let isCRLF =
                    block[index] == "\r" && index + 1 < block.endIndex && block[index + 1] == "\n"
                let end = index + (isCRLF ? 2 : 1)
                result.append(block[index..<end])
                index = end
            }
        }
        return result
    }

    private func cutBlock(_ text: [Unicode.Scalar], into result: inout [ArraySlice<Unicode.Scalar>]) {
        let ends = bestPath(text)
        var unknownStart = 0
        var index = 0

        // Consecutive single characters may form a word the dictionary lacks.
        func flushUnknown(upTo end: Int) {
            let unknown = text[unknownStart..<end]
            if unknown.count > 1, !lexicon.isWord(unknown) {
                cutUnknown(unknown, into: &result)
            } else {
                for position in unknown.indices { result.append(text[position...position]) }
            }
        }
        while index < text.count {
            let end = ends[index]
            if end - index > 1 {
                flushUnknown(upTo: index)
                result.append(text[index..<end])
                unknownStart = end
            }
            index = end
        }
        flushUnknown(upTo: text.count)
    }

    /// For each position, the end of the best word that starts there.
    private func bestPath(_ text: [Unicode.Scalar]) -> [Int] {
        var scores = [Double](repeating: 0, count: text.count + 1)
        var ends = [Int](repeating: 0, count: text.count)
        for start in stride(from: text.count - 1, through: 0, by: -1) {
            var candidates = lexicon.words(in: text, at: start)
            if candidates.isEmpty { candidates = [(1, 1)] }
            var best = -Double.infinity
            for (length, frequency) in candidates {
                let score = log(Double(frequency)) - lexicon.logTotal + scores[start + length]
                // Ties go to the longer word, as Python's tuple comparison does.
                if score >= best {
                    best = score
                    ends[start] = start + length
                }
            }
            scores[start] = best
        }
        return ends
    }

    // MARK: Unknown words

    private static let minimum = -3.14e100
    // States in alphabetical order, so that ties resolve as in jieba: B, E, M, S.
    private static let start = [-0.26268660809250016, minimum, minimum, -1.4652633398537678]
    private static let transitions: [[Double]] = [
        [minimum, -0.510825623765990, -0.916290731874155, minimum],
        [-0.5897149736854513, minimum, minimum, -0.8085250474669937],
        [minimum, -0.33344856811948514, -1.2603623820268226, minimum],
        [-0.7211965654669841, minimum, minimum, -0.6658631448798212],
    ]
    private static let predecessors = [[1, 3], [0, 2], [0, 2], [1, 3]]

    private func cutUnknown(
        _ text: ArraySlice<Unicode.Scalar>, into result: inout [ArraySlice<Unicode.Scalar>]
    ) {
        for (block, isHan) in text.runs(where: Self.isCommonHan) {
            if isHan {
                cutWithHMM(block, into: &result)
            } else {
                cutLatin(block, into: &result)
            }
        }
    }

    private func cutWithHMM(
        _ text: ArraySlice<Unicode.Scalar>, into result: inout [ArraySlice<Unicode.Scalar>]
    ) {
        var scores = (0..<4).map { state in
            Self.start[state] + (lexicon.emission(state: state, text.first!) ?? Self.minimum)
        }
        var history: [[Int]] = []
        for scalar in text.dropFirst() {
            var next = [Double](repeating: 0, count: 4)
            var previous = [Int](repeating: 0, count: 4)
            for state in 0..<4 {
                let emission = lexicon.emission(state: state, scalar) ?? Self.minimum
                var best = -Double.infinity
                for candidate in Self.predecessors[state] {
                    let score = scores[candidate] + Self.transitions[candidate][state] + emission
                    if score >= best {
                        best = score
                        previous[state] = candidate
                    }
                }
                next[state] = best
            }
            scores = next
            history.append(previous)
        }
        // A word can only finish in E or S.
        var state = scores[3] >= scores[1] ? 3 : 1
        var states = [state]
        for previous in history.reversed() {
            state = previous[state]
            states.append(state)
        }
        states.reverse()

        var begin = text.startIndex
        var emitted = text.startIndex
        for (index, state) in zip(text.indices, states) {
            switch state {
            case 0: begin = index
            case 1:
                result.append(text[begin...index])
                emitted = index + 1
            case 3:
                result.append(text[index...index])
                emitted = index + 1
            default: break
            }
        }
        if emitted < text.endIndex { result.append(text[emitted...]) }
    }

    /// Split on `[a-zA-Z0-9]+(?:\.\d+)?%?`, keeping both matches and separators.
    private func cutLatin(
        _ text: ArraySlice<Unicode.Scalar>, into result: inout [ArraySlice<Unicode.Scalar>]
    ) {
        var separator = text.startIndex
        var index = text.startIndex
        while index < text.endIndex {
            guard Self.isAlphanumeric(text[index]) else {
                index += 1
                continue
            }
            if separator < index { result.append(text[separator..<index]) }
            var end = index
            while end < text.endIndex, Self.isAlphanumeric(text[end]) { end += 1 }
            if end + 1 < text.endIndex, text[end] == ".", text[end + 1].isDecimalDigit {
                end += 1
                while end < text.endIndex, text[end].isDecimalDigit { end += 1 }
            }
            if end < text.endIndex, text[end] == "%" { end += 1 }
            result.append(text[index..<end])
            index = end
            separator = end
        }
        if separator < text.endIndex { result.append(text[separator...]) }
    }

    private static func isCommonHan(_ scalar: Unicode.Scalar) -> Bool {
        (0x4E00...0x9FD5).contains(scalar.value)
    }

    private static func isAlphanumeric(_ scalar: Unicode.Scalar) -> Bool {
        scalar.isASCIILetter || ("0"..."9").contains(scalar)
    }

    private static func isWordCharacter(_ scalar: Unicode.Scalar) -> Bool {
        isCommonHan(scalar) || isAlphanumeric(scalar) || "+#&._%-".unicodeScalars.contains(scalar)
    }
}
