"""核对行号、列名冲突、不同对齐策略与提示。"""

import unittest

import polars as pl

from package.shared._error import GmlError
from package.shared.rows import take_rows

from .execute import merge_columns
from .preview import preview


class MergeTests(unittest.TestCase):
    def test_any_number_of_tables_keeps_predictions_and_does_not_mutate(self):
        table = pl.DataFrame({"原行号": [2, 1], "实际值": [1, 0], "预测值": [0, 0]})
        merged = merge_columns([table] * 6)
        self.assertEqual(merged.width, 8)
        self.assertEqual(merged.columns[-1], "预测值 (6)")
        self.assertEqual(merged.target, "实际值")
        self.assertEqual(merged.row_ids.to_list(), [2, 1])
        self.assertEqual(table.columns, ["原行号", "实际值", "预测值"])

    def test_existing_suffixes_are_never_overwritten(self):
        a = pl.DataFrame({"温度": [1], "温度 (2)": [2]})
        result = merge_columns([a, pl.DataFrame({"温度": [3]})])
        self.assertEqual(result.columns, ["温度", "温度 (2)", "温度 (3)"])
        self.assertEqual(result.row(0), (1, 2, 3))

    def test_slice_order_and_unmarked_input(self):
        raw = pl.DataFrame({"值": [10, 20, 30]})
        part = take_rows(raw, [2, 0, 1], columns=["值"])
        merged = merge_columns([part, pl.DataFrame({"编号": ["甲", "乙", "丙"]})])
        self.assertEqual(merged.rows(), [(30, "丙"), (10, "甲"), (20, "乙")])
        self.assertEqual(merged.row_ids.to_list(), [3, 1, 2])

    def test_inner_keeps_only_common_ids_in_first_order(self):
        a = pl.DataFrame({"原行号": [4, 3, 1, 2], "甲": [40, 30, 10, 20]})
        b = pl.DataFrame({"原行号": [1, 2, 4], "乙": [11, 22, 44]})
        c = pl.DataFrame({"原行号": [1, 4], "丙": [12, 45]})
        with self.assertRaises(GmlError) as caught:
            merge_columns([a, b, c])
        self.assertEqual(caught.exception.code, "ROW_COUNT_MISMATCH")
        self.assertEqual(caught.exception.details["shapes"], [(4, 2), (3, 2), (2, 2)])
        result = merge_columns([a, b, c], align="inner")
        self.assertEqual(result.rows(), [(4, 40, 44, 45), (1, 10, 11, 12)])

    def test_position_allows_mismatched_ids_with_warning(self):
        a = pl.DataFrame({"原行号": [1], "甲": [2]})
        b = pl.DataFrame({"原行号": [9], "乙": [3]})
        with self.assertRaisesRegex(GmlError, "原行号不同"):
            merge_columns([a, b])
        with self.assertRaisesRegex(GmlError, "没有共同"):
            merge_columns([a, b], align="inner")
        result = merge_columns([a, b], align="position")
        self.assertEqual(result["乙"].item(), 3)
        self.assertIn("按位置", preview(result)["warnings"][0])

    def test_raw_features_and_predictions_can_be_mixed(self):
        features = pl.DataFrame({"花萼宽度": [3.5]})
        predicted = pl.DataFrame({"原行号": [1], "实际值": [1], "预测值": [0]})
        result = merge_columns([features, predicted])
        self.assertEqual(result["花萼宽度"].item(), 3.5)
        self.assertIn("数据泄漏", preview(result)["warnings"][0])

    def test_conflicting_labels_warn_instead_of_rejecting(self):
        a = pl.DataFrame({"实际值": [1], "预测值": [1]})
        b = pl.DataFrame({"实际值": [0], "预测值": [1]})
        result = merge_columns([a, b])
        self.assertEqual(result["实际值 (2)"].item(), 0)
        self.assertIn("数据泄漏", preview(result)["warnings"][0])

    def test_invalid_tables_and_ids(self):
        a = pl.DataFrame({"原行号": [1, 2]})
        for keys in ([1, 1], [1, None], ["", "A"], [1.0, float("nan")]):
            with self.subTest(keys=keys), self.assertRaisesRegex(GmlError, "第 2 张表"):
                merge_columns([a, pl.DataFrame({"原行号": keys})])
        with self.assertRaisesRegex(GmlError, "第 2 个输入"):
            merge_columns([a, 3])
        with self.assertRaisesRegex(GmlError, "至少 2 张"):
            merge_columns([a])
        with self.assertRaisesRegex(GmlError, "行位置"):
            merge_columns([a, a], align="unknown")
