"""逐行比较文本，检查相似度、匹配阈值和原表信息。"""

from math import sqrt
import unittest

import polars as pl

from package.shared._error import GmlError
from package.shared.rows import DataSlice

from .execute import text_similarity


class TextSimilarityTests(unittest.TestCase):
    def setUp(self):
        self.columns = {"left_column": "原文", "right_column": "候选"}
        self.data = DataSlice(
            {
                "原文": ["  ＡＢＣ　纸  ", "甲乙丙", "甲", "甲甲"],
                "候选": ["abc  纸", "甲乙丁", "乙", "甲"],
                "标签": [1, 0, 0, 1],
            }
        )
        self.data.target, self.data.task = "标签", "classification"
        self.data.row_ids = pl.Series("原行号", [8, 3, 6, 2])

    def test_preserve_input_and_slice_metadata(self):
        original = self.data.clone()
        result = text_similarity(self.data, **self.columns)
        self.assertEqual(result.columns, [*original.columns, "相似度", "是否匹配"])
        self.assertTrue(result.select(original.columns).equals(original))
        self.assertTrue(self.data.equals(original))
        self.assertEqual(result.row_ids.to_list(), [8, 3, 6, 2])
        self.assertEqual((result.target, result.task), ("标签", "classification"))
        self.assertEqual(result["是否匹配"].to_list(), [True, False, False, True])

    def test_character_counts_are_independent_of_other_rows(self):
        scores = text_similarity(self.data, **self.columns)["相似度"]
        # 甲乙丙和甲乙丁各有五个特征，共享甲、乙和甲乙。
        for score, expected in zip(scores, [1, 3 / 5, 0, 2 / sqrt(5)], strict=True):
            self.assertAlmostEqual(score, expected)
        pair = self.data.slice(1, 1)
        alone = text_similarity(pair, **self.columns, threshold=scores[1])
        self.assertEqual(alone["相似度"][0], scores[1])
        self.assertTrue(alone["是否匹配"][0])

    def test_threshold_includes_endpoints(self):
        for threshold, expected in [(0, [True] * 4), (1, [True, False, False, False])]:
            rows = text_similarity(self.data, **self.columns, threshold=threshold)
            self.assertEqual(rows["是否匹配"].to_list(), expected)
        for threshold in (-0.1, 1.1, True, "0.8", float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(GmlError):
                text_similarity(self.data, **self.columns, threshold=threshold)

    def test_invalid_columns_and_output_conflicts(self):
        for changes in (
            {"left_column": ""},
            {"right_column": "缺失"},
            {"right_column": "原文"},
            {"left_column": "标签"},
        ):
            with self.subTest(changes=changes), self.assertRaises(GmlError):
                text_similarity(self.data, **{**self.columns, **changes})
        for invalid in (None, "  \t"):
            data = pl.DataFrame({"原文": ["甲", "乙"], "候选": ["甲", invalid]})
            with self.subTest(invalid=invalid), self.assertRaises(GmlError):
                text_similarity(data, **self.columns)
        for name in ("相似度", "是否匹配"):
            data = self.data.with_columns(pl.lit(1).alias(name))
            with self.subTest(name=name), self.assertRaises(GmlError):
                text_similarity(data, **self.columns)
