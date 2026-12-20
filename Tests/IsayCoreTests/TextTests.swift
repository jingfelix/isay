import XCTest

@testable import IsayCore

final class TextTests: XCTestCase {
    func testEnglishNumbers() throws {
        for (digits, expected) in [
            "0": "zero", "15": "fifteen", "42": "forty-two", "110": "one hundred and ten",
            "1001": "one thousand and one", "1234567":
                "one million, two hundred and thirty-four thousand, five hundred and sixty-seven",
        ] {
            XCTAssertEqual(try NumberWords.cardinal(digits, and: true), expected)
        }
        XCTAssertEqual(NumberWords.ordinal("twenty-one"), "twenty-first")
        let normalizer = EnglishNormalizer()
        XCTAssertEqual(try normalizer.normalize("Dr. Who in 1905"), "doctor. Who in  nineteen oh five ")
        XCTAssertEqual(try normalizer.normalize("$5.50"), "  five  dollars,  fifty  cents ")
        XCTAssertThrowsError(try normalizer.normalize(String(repeating: "9", count: 40)))
    }

    func testPinyinTokens() {
        XCTAssertEqual(PinyinTokens.split(Array("zhong1".unicodeScalars)), ["zh0", "ong1"])
        XCTAssertEqual(PinyinTokens.split(Array("lü4".unicodeScalars)), ["l0", "v4"])
        XCTAssertEqual(PinyinTokens.split(Array("an5".unicodeScalars)), ["an5"])
        XCTAssertNil(PinyinTokens.split(Array("abc".unicodeScalars)))
    }

    func testSentenceSplitting() {
        XCTAssertEqual(Passages.split("你好。再见。", minimumCount: 10), ["你好。再见。"])
        XCTAssertEqual(
            Passages.split("第一句话已经足够长了！？第二句话也是足够长的。尾巴", minimumCount: 10),
            ["第一句话已经足够长了！？", "第二句话也是足够长的。尾巴"])
        XCTAssertEqual(Passages.split("  \n ", minimumCount: 1), [])
    }

    /// Uses the files from `isay setup`; scripts/compare_text.py covers far more.
    func testSymbolsForMixedText() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../models").standardizedFileURL
        let files = ZipVoiceFiles(root: root)
        try XCTSkipUnless((try? files.validate(.zipvoice)) != nil, "run `make setup` first")
        let tokenizer = try Tokenizer(tokens: files.tokens, espeakData: files.espeakData)
        XCTAssertEqual(
            tokenizer.encode("今天是2026年10月14日。"),
            [
                268, 249, 302, 229, 301, 222, 210, 270, 255, 210, 270, 266, 276, 230, 301, 220, 353, 330, 301, 220,
                300, 222, 299, 222, 10,
            ])
        XCTAssertEqual(
            tokenizer.encode("Hello, this is a voice test. 123").prefix(12),
            [20, 59, 24, 120, 27, 100, 8, 3, 41, 74, 31, 3])
        XCTAssertEqual(tokenizer.symbols(for: "一行<zhong1>[laughter]"), ["y0", "i4", "x0", "ing2", "zh0", "ong1", "[laughter]"])
    }
}
