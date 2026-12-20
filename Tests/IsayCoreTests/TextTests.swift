import XCTest

@testable import IsayCore

final class TextTests: XCTestCase {
    func testChineseNumbers() {
        let normalizer = ChineseNumberNormalizer()
        for (text, expected) in [
            "今天是2026年10月14日": "今天是二零二六年十月十四日", "涨了12.5%": "涨了百分之十二点五",
            "3/4": "四分之三", "-5℃": "-五摄氏度", "10010": "一万零一十", "3-5个": "三到五个", "没有数字": "没有数字",
            "12345678901234567890": "12345678901234567890",
        ] {
            XCTAssertEqual(normalizer.normalize(text), expected)
        }
    }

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
        XCTAssertEqual(PinyinConverter.tokens(forToneNumbered: Array("zhong1".unicodeScalars)), ["zh0", "ong1"])
        XCTAssertEqual(PinyinConverter.tokens(forToneNumbered: Array("lü4".unicodeScalars)), ["l0", "v4"])
        XCTAssertEqual(PinyinConverter.tokens(forToneNumbered: Array("an5".unicodeScalars)), ["an5"])
        XCTAssertNil(PinyinConverter.tokens(forToneNumbered: Array("abc".unicodeScalars)))
    }

    func testSentenceSplitting() {
        XCTAssertEqual(Engine.split("你好。再见。", minimumCount: 10), ["你好。再见。"])
        XCTAssertEqual(
            Engine.split("第一句话已经足够长了！？第二句话也是足够长的。尾巴", minimumCount: 10),
            ["第一句话已经足够长了！？", "第二句话也是足够长的。尾巴"])
        XCTAssertEqual(Engine.split("  \n ", minimumCount: 1), [])
    }

    /// Uses the dictionaries from `isay setup`; scripts/compare_text.py covers far more.
    func testSymbolsForMixedText() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../models").standardizedFileURL
        let files = ModelFiles(root: root)
        try XCTSkipUnless((try? files.validate()) != nil, "run `make setup` first")
        let tokenizer = try Tokenizer(tokens: files.tokens, lexicon: files.lexicon, espeakData: files.espeakData)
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
