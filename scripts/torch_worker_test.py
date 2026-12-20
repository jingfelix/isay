"""These tests exercise text chunking without importing PyTorch or any models."""

import unittest
from torch_worker import split_text


class ChunkingTest(unittest.TestCase):
    def test_chinese_short_sentences_are_merged(self):
        self.assertEqual(split_text("你好。今天我们一起测试语音合成。再见。", 10),
                         ["你好。今天我们一起测试语音合成。再见。"])

    def test_english_sentence_boundaries(self):
        self.assertEqual(split_text("This is the first sentence. This is the second sentence!", 10),
                         ["This is the first sentence.", "This is the second sentence!"])

    def test_long_paragraph_preserves_every_character(self):
        text = "这是第一句比较长的中文测试。\n这是第二句比较长的中文测试！最后一句比较长的中文测试。"
        chunks = split_text(text, 10)
        self.assertEqual(len(chunks), 3)
        self.assertEqual("".join(chunks), text.replace("\n", ""))

    def test_empty_text(self):
        self.assertEqual(split_text(" \n ", 10), [])


if __name__ == "__main__":
    unittest.main()
