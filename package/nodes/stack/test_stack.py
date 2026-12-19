"""按行追加保留记录顺序，缺列时按用户选择处理。"""

import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError

from .definition import SPEC
from .execute import stack_tables
from .preview import preview


class StackTests(unittest.TestCase):
    def test_aligns_by_name_and_preserves_order_and_duplicates(self):
        left = pl.DataFrame({"编号": ["007", "001"], "金额": [1, 2]})
        right = pl.DataFrame({"金额": [2.0, 0.5], "编号": ["001", "009"]})
        result = stack_tables(left, right)
        expected = pl.DataFrame(
            {
                "编号": ["007", "001", "001", "009"],
                "金额": [1.0, 2.0, 2.0, 0.5],
            }
        )
        assert_frame_equal(result, expected)
        self.assertEqual(left.height, 2)
        self.assertEqual(right.columns, ["金额", "编号"])

    def test_missing_columns_are_listed_by_source(self):
        left = pl.DataFrame({"编号": [1], "数量": [2]})
        right = pl.DataFrame({"编号": [2], "金额": [8]})
        self.assertIs(SPEC["params"]["allow_missing"]["default"], False)
        with self.assertRaisesRegex(GmlError, "数量.*金额.*保留不同的列") as caught:
            stack_tables(left, right)
        self.assertEqual(caught.exception.field, "allow_missing")
        self.assertEqual(
            caught.exception.details, {"leftOnly": ["数量"], "rightOnly": ["金额"]}
        )

    def test_union_fills_only_missing_values(self):
        left = pl.DataFrame({"编号": [1], "数量": [2]})
        right = pl.DataFrame({"金额": [8], "编号": [2]})
        page = preview(stack_tables(left, right, allow_missing=True))
        self.assertEqual(page["columns"], ["编号", "数量", "金额"])
        self.assertEqual(page["rows"], [[1, 2, None], [2, None, 8]])

    def test_invalid_inputs_identify_the_port_or_setting(self):
        data = pl.DataFrame({"值": [1]})
        with self.assertRaises(GmlError) as caught:
            stack_tables(data, None)
        self.assertEqual(caught.exception.port, "right")
        with self.assertRaises(GmlError) as caught:
            stack_tables(data, data, allow_missing="false")
        self.assertEqual(caught.exception.field, "allow_missing")

    def test_incompatible_types_keep_the_original_error(self):
        with self.assertRaisesRegex(GmlError, "同名列") as caught:
            stack_tables(pl.DataFrame({"值": [[1]]}), pl.DataFrame({"值": [2]}))
        self.assertIsInstance(caught.exception.__cause__, pl.exceptions.PolarsError)
