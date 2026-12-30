"""验证空值、唯一值和各类列的数值摘要。"""

import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError
from package.shared.profile import METRICS, overview
from package.shared.table_preview import column_stats

from .execute import profile_table
from .preview import preview


class ProfileTests(unittest.TestCase):
    def test_preview_and_export_share_legacy_fields_and_column_order(self):
        frame = pl.DataFrame(
            {
                "^价$": [1.0, 1.0, 4.0, float("nan"), None],
                "地区": ["甲", "甲", "乙", None, None],
                "空": [None] * 5,
            }
        )
        for data in (frame, frame.clear()):
            expected = profile_table(data)
            items = column_stats(data, data.columns)
            for item, row in zip(items, expected.iter_rows(named=True), strict=True):
                self.assertEqual(item["name"], row["列名"])
                for field in METRICS:
                    self.assertEqual(item["metrics"].get(field), row[field])
        fields = ["空值比例", "中位数", "标准差"]
        custom = overview(frame, ["地区", "^价$"], fields)
        self.assertEqual(custom.columns, ["列名", *fields])
        self.assertEqual(custom["列名"].to_list(), ["地区", "^价$"])
        self.assertEqual(custom["中位数"].to_list(), [None, 1])
        self.assertAlmostEqual(custom["标准差"][1], 3**0.5)
        item = column_stats(frame, ["^价$"], fields, False)[0]
        self.assertNotIn("bins", item)
        self.assertNotIn("唯一值数", item["metrics"])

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
