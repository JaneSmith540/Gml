"""用同一个模型预测无标签新表和带原始行号的切片。"""

from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import polars as pl

from package.shared._error import GmlError
from package.shared.rows import take_rows

from .definition import SPEC, TYPE
from .execute import infer_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class InferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from package.shared.training import train

        cls.data = pl.DataFrame(
            {
                "x": [0, 1, 2, 8, 9, 10],
                "y": [1, 1, 1, 1, 1, 1],
                "target": ["低"] * 3 + ["高"] * 3,
            }
        )
        cls.fitted = train(cls.data, algorithm="tree")

    def test_unlabeled_data_preserves_order_and_class_names(self):
        self.assertEqual(TYPE, "table.Infer@1")
        self.assertEqual(SPEC["inputs"], {"data": "Frame", "model": "Fitted"})
        new = pl.DataFrame({"编号": ["009", "007"], "y": [1, 1], "x": [10, 0]})
        result = infer_table(new, self.fitted, id_column="编号")
        self.assertEqual(result["编号"].to_list(), ["009", "007"])
        self.assertEqual(result["预测值"].to_list(), ["高", "低"])
        self.assertEqual(result["概率_高"].to_list(), [1.0, 0.0])
        self.assertEqual(result["概率_低"].to_list(), [0.0, 1.0])
        json.dumps(preview(result), allow_nan=False)

    def test_regression_on_slice_keeps_original_row_ids(self):
        from package.shared.training import train

        data = pl.DataFrame({"x": [1, 2, 3, 4], "target": [3, 5, 7, 9]})
        fitted = train(data, task="regression")
        part = take_rows(data, [3, 0], columns=["x"])
        result = infer_table(part, fitted)
        self.assertEqual(result.columns, ["原行号", "预测值"])
        self.assertEqual(result["原行号"].to_list(), [4, 1])
        self.assertAlmostEqual(result["预测值"][0], 9)
        self.assertAlmostEqual(result["预测值"][1], 3)
        self.assertEqual(infer_table(data, fitted)["原行号"].to_list(), [1, 2, 3, 4])

    def test_input_and_id_errors_are_locatable(self):
        with self.assertRaises(GmlError) as caught:
            infer_table(self.data, None)
        self.assertEqual(caught.exception.port, "model")
        for bad in (self.data.clear(), self.data.drop("x")):
            with self.assertRaises(GmlError) as caught:
                infer_table(bad, self.fitted)
            self.assertEqual(caught.exception.port, "data")
        for column in ("缺少的列", "预测值", "概率_高"):
            with self.subTest(column=column), self.assertRaises(GmlError) as caught:
                data = self.data.with_columns(预测值=0, 概率_高=0)
                infer_table(data, self.fitted, id_column=column)
            self.assertEqual(caught.exception.field, "id_column")

    def test_internal_exception_is_not_exposed_in_preview(self):
        cause = ValueError("internal details")
        with patch.object(self.fitted.model, "predict", side_effect=cause):
            with self.assertRaises(GmlError) as caught:
                infer_table(self.data, self.fitted)
        self.assertIs(caught.exception.__cause__, cause)
        self.assertNotIn(str(cause), json.dumps(caught.exception.to_dict()))
