"""公式计算不能改写上游数据或丢失样本对应关系。"""

import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError
from package.shared.rows import DataSlice

from .definition import SPEC
from .execute import expression
from .preview import preview


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        data = DataSlice({"sepal width (cm)": [2.0, None, 3.0], "target": [1, 0, 1]})
        data.row_ids = pl.Series([9, 4, 6])
        data.target, data.task = "target", "classification"
        data.fold_source = object()
        self.data = data

    def test_default_clones_and_preserves_original_fold(self):
        result = expression(
            self.data, expression=SPEC["params"]["expression"]["default"]
        )
        self.assertIsNot(result, self.data)
        self.assertIs(result.fold_source, self.data.fold_source)
        assert_frame_equal(result, self.data)

    def test_new_feature_keeps_ids_and_target_without_replaying_old_rows(self):
        result = expression(
            self.data, expression='df["新列"] = df["sepal width (cm)"] + 5'
        )
        self.assertEqual(result["新列"].to_list(), [7.0, None, 8.0])
        self.assertNotIn("新列", self.data.columns)
        self.assertEqual(result.row_ids.to_list(), [9, 4, 6])
        self.assertEqual((result.target, result.task), ("target", "classification"))
        self.assertIsNone(result.fold_source)

    def test_literal_column_name_and_replacement_dont_mutate_input(self):
        data = pl.DataFrame({"*": [2, None, 4], "x": [4, 5, 6]})
        result = expression(
            data, expression='df["*"] = df["*"].fill_null(df["*"].mean())'
        )
        self.assertEqual(result.rows(), [(2, 4), (3, 5), (4, 6)])
        self.assertIsNone(data["*"][1])
        flag = expression(result, expression='df["标记"] = (df["x"] - df["*"]) >= 2')
        self.assertEqual(flag["标记"].to_list(), [True] * 3)

    def test_projection_of_predictions_keeps_row_numbers(self):
        table = pl.DataFrame({"原行号": [8, 5], "预测值": [0.25, 0.5]})
        result = expression(table, expression='df["预测值"] * 100')
        self.assertEqual(result.rows(), [(25.0,), (50.0,)])
        self.assertEqual(result.row_ids.to_list(), [8, 5])

    def test_sum_is_a_one_cell_table_without_row_identity(self):
        page = preview(expression(self.data, expression='df["target"].sum()'))
        self.assertEqual((page["columns"], page["rows"]), (["结果"], [[2]]))
        single = self.data.head(1)
        single.row_ids = pl.Series([9])
        self.assertFalse(
            hasattr(expression(single, expression='df["target"].sum()'), "row_ids")
        )

    def test_unsupported_code_and_wrong_inputs_report_the_location(self):
        for code in (
            "",
            "df[",
            "import sys",
            'df["x"] = 1; df["y"] = 2',
            'df["target"].__class__',
            'df["target"].to_list()',
            'print("x")',
            '"a" * 1000000000',
            "2 ** 10000",
            'df["target"] + "x"',
        ):
            with self.subTest(code=code), self.assertRaises(GmlError) as caught:
                expression(self.data, expression=code)
            self.assertEqual(caught.exception.field, "expression")
        with self.assertRaises(GmlError) as caught:
            expression(None)
        self.assertEqual(caught.exception.port, "data")
