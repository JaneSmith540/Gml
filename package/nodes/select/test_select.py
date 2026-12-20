"""选列保留行序、行号和列类型，列名的含义以输入表为准。"""

import unittest

import polars as pl

from package.shared._error import GmlError
from package.shared.rows import DataSlice

from .definition import SPEC
from .execute import select_columns
from .preview import preview


class SelectTests(unittest.TestCase):
    def test_swap_names_and_read_literal_names_more_than_once(self):
        data = pl.DataFrame({"*": ["01", "02"], "^a$": [1, 2], "a": [3, 4]})
        pairs = [["^a$", "*"], ["*", "^a$"], ["*", "编号"]]
        result = select_columns(data, columns={"pairs": pairs})
        self.assertEqual(result.columns, ["*", "^a$", "编号"])
        self.assertEqual(preview(result)["rows"], [[1, "01", "01"], [2, "02", "02"]])
        self.assertEqual(data.columns, ["*", "^a$", "a"])

    def test_keep_fold_only_for_unchanged_columns(self):
        data = DataSlice({"x": [1, 3], "y": [7, 8]})
        data.target, data.task = "y", "regression"
        data.row_ids = pl.Series("原行号", [5, 2])
        data.fold_source, data.fold_side = object(), "first"
        self.assertEqual(SPEC["params"]["columns"]["default"], {})
        for columns in ({}, {"pairs": [["x", "x"], ["y", "y"]]}):
            self.assertIs(
                select_columns(data, columns=columns).fold_source, data.fold_source
            )
        result = select_columns(data, columns={"pairs": [["y", "金额"], ["x", "x"]]})
        self.assertEqual((result.target, result.task), ("金额", "regression"))
        self.assertEqual(result.row_ids.to_list(), [5, 2])
        self.assertIsNone(result.fold_source)
        self.assertEqual(result.fold_side, "")
        only_x = select_columns(result, columns={"pairs": [["x", "x"]]})
        self.assertEqual((only_x.target, only_x.task), ("", "auto"))
        self.assertEqual(data.target, "y")

    def test_preserve_ids_when_dropping_prediction_identifiers(self):
        rows = pl.DataFrame({"原行号": [8, 3], "实际值": [1, 0], "预测值": [1, 1]})
        rows.task = "classification"
        kept = select_columns(
            rows, columns={"pairs": [["实际值", "标签"], ["预测值", "模型 A"]]}
        )
        self.assertEqual(kept.row_ids.to_list(), [8, 3])
        self.assertEqual((kept.target, kept.task), ("标签", "classification"))
        self.assertEqual(kept.columns, ["标签", "模型 A"])

    def test_invalid_data_and_column_pairs(self):
        with self.assertRaises(GmlError) as caught:
            select_columns(pl.DataFrame())
        self.assertEqual(caught.exception.port, "data")
        data = pl.DataFrame({"x": [1]})
        for columns in (
            ["x"],
            {"extra": []},
            {"pairs": []},
            {"pairs": ["xy"]},
            {"pairs": [["x", " "]]},
        ):
            with self.subTest(columns=columns), self.assertRaises(GmlError) as caught:
                select_columns(data, columns=columns)
            self.assertEqual(caught.exception.field, "columns")
        with self.assertRaisesRegex(GmlError, "重复.*第 2 项"):
            select_columns(data, columns={"pairs": [["x", "z"], ["x", "z"]]})
