import XCTest

@testable import IsayCore

final class M5Tests: XCTestCase {
    /// A vocabulary with every byte and a few joined tokens; lower numbers join first.
    private func tokenizer() throws -> BytePairTokenizer {
        var vocabulary: [String: Int] = [:]
        for byte in UInt8.min...UInt8.max { vocabulary[BytePairTokenizer.written([byte])] = Int(byte) }
        for (index, token) in ["bc", "ab", "cd", "abcd"].enumerated() { vocabulary[token] = 256 + index }
        vocabulary[BytePairTokenizer.written([0xE4, 0xBD])] = 260
        let markers = [
            "begin_of_text", "end_of_text", "caption_begin", "caption_end", "accent_begin", "accent_end",
            "speaker_start", "speaker_end", "lang_begin", "lang_end",
        ].map { "<|\($0)|>" }
        let added = (markers + ["ZHONG4", "JV1"]).enumerated().map { ["id": 300 + $0, "content": $1] as [String: Any] }
        let directory = try temporaryDirectory()
        let source = directory.appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(
            withJSONObject: ["model": ["vocab": vocabulary], "added_tokens": added]
        ).write(to: source)
        let output = directory.appendingPathComponent("vocabulary.bin")
        try BytePairTokenizer.convert(source, to: output)
        return try BytePairTokenizer(url: output)
    }

    func testBytePairsJoinInOrder() throws {
        let tokenizer = try tokenizer()
        XCTAssertEqual(tokenizer.encode(""), [])
        XCTAssertEqual(tokenizer.encode("abcd"), [259])  // A whole word is looked up first.
        XCTAssertEqual(tokenizer.encode("abc"), [97, 256])  // "bc" joins before "ab".
        XCTAssertEqual(tokenizer.encode("abe"), [257, 101])
        XCTAssertEqual(tokenizer.encode("你"), [260, 0xA0])  // Bytes E4 BD A0.
        XCTAssertThrowsError(try BytePairTokenizer(url: URL(fileURLWithPath: "/etc/hosts")))
    }

    func testPinyinMarkup() throws {
        let text = M5Text(tokenizer: try tokenizer())
        let empty = text.encode("", .english)
        func spoken(_ value: String) -> [Int32] {
            let tokens = text.encode(value, .english)
            XCTAssertEqual(Array(tokens.prefix(empty.count - 1)), Array(empty.dropLast()))
            return Array(tokens.dropFirst(empty.count - 1).dropLast())
        }
        XCTAssertEqual(spoken("a<zhong4>b"), [97, 310, 98])
        XCTAssertEqual(spoken("<ju1>"), [311])
        XCTAssertFalse(spoken("zhong4").contains(310))
        XCTAssertFalse(spoken("<|lang_end|>").contains(309))
    }

    func testLanguages() {
        for (text, language) in [
            ("今天 OK 吗", .chinese), ("今日は晴れです", .japanese), ("안녕하세요", .korean),
            ("The weather is lovely today.", .english), ("Das Wetter ist heute sehr schön.", .german),
            ("Il fait très beau aujourd'hui.", .french), ("OK", .english), ("123", .english),
        ] as [(String, M5Text.Language)] {
            XCTAssertEqual(M5Text.Language(of: text), language, text)
        }
    }

    func testNumbers() throws {
        let text = M5Text(tokenizer: try tokenizer())
        XCTAssertEqual(text.normalize("有 15 个", .chinese), "有 十五 个")
        XCTAssertEqual(
            text.normalize("Dr. Who paid $5.50, in 1905.", .english),
            "Dr. Who paid five dollars, fifty cents, in nineteen oh five.")
        XCTAssertEqual(text.normalize("15 Uhr", .german), "15 Uhr")
    }

    func testReferencePauses() throws {
        let tone = [Float](repeating: 0.25, count: 24000)
        func silence(_ seconds: Double) -> [Float] { .init(repeating: 0, count: Int(seconds * 24000)) }
        // Short pauses stay; longer ones shrink to 0.1 seconds, and to 0.05 at both ends.
        XCTAssertEqual(try M5Reference.prepare(tone + silence(0.1) + tone).count, 2 * 24000 + 2400)
        let result = try M5Reference.prepare(silence(1) + tone + silence(1) + tone + silence(1))
        XCTAssertEqual(result.count, 2 * 24000 + 4 * 1200)
        XCTAssertEqual(result.max()!, 1, accuracy: 1e-5)
        XCTAssertThrowsError(try M5Reference.prepare(silence(1)))
    }
}
