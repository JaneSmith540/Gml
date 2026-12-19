"""验证空值、唯一值和各类列的数值摘要。"""

import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError

from .execute import profile_table
from .preview import preview


class ProfileTests(unittest.TestCase):
    def test_nan_and_null_are_missing_and_excluded_from_statistics(self):
        data = pl.DataFrame(
            {
                "^值$": [1.0, 1.0, 4.0, float("nan"), None],
                "组别": ["甲", "乙", "甲", None, "乙"],
                "通过": [False, False, True, None, None],
            }
        )
        original = data.clone()
        result = profile_table(data)
        self.assertEqual(
            result.rows(),
            [
                ("^值$", "Float64", 2, 0.4, 2, 1.0, 2.0, 4.0),
                ("组别", "String", 1, 0.2, 2, None, None, None),
                ("通过", "Boolean", 2, 0.4, 2, None, None, None),
            ],
        )
        self.assertEqual(preview(result, offset=1, limit=1)["rows"][0][0], "组别")
        assert_frame_equal(data, original)

    def test_all_missing_and_empty_tables_keep_the_same_schema(self):
        data = pl.DataFrame({"值": [None, None]}, schema={"值": pl.Int64})
        missing = profile_table(data)
        empty = profile_table(data.clear())
        self.assertEqual(missing.schema, empty.schema)
        self.assertEqual(missing.row(0)[2:], (2, 1.0, 0, None, None, None))
        self.assertEqual(empty.row(0)[2:], (0, None, 0, None, None, None))

    def test_wrong_input_points_to_the_data_port(self):
        for data in (None, pl.DataFrame()):
            with self.subTest(data=data), self.assertRaises(GmlError) as caught:
                profile_table(data)
            self.assertEqual(caught.exception.port, "data")
