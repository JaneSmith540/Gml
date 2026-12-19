"""表格预览只负责显示，不更改内核里的原始数据。"""

from datetime import date
import json
import unittest

import polars as pl

from .table_preview import preview


class TablePreviewTests(unittest.TestCase):
    def test_page_preserves_order_and_whole_table_counts(self):
        frame = pl.DataFrame({"编号": ["01", "02", "03"], "分数": [None, 4, 7]})
        page = preview(frame, 1, 1)
        self.assertEqual(page["rows"], [["02", 4]])
        self.assertEqual(page["summary"], "3 行 × 2 列")
        self.assertEqual(page["total"], 3)
        self.assertEqual(page["columns"], ["编号", "分数"])
        self.assertEqual(page["profiles"][1]["nulls"], 1)
        self.assertEqual(preview(frame, 3)["rows"], [])
        self.assertEqual(preview(pl.DataFrame())["rows"], [])

    def test_json_preserves_identifiers_and_marks_truncation(self):
        frame = pl.DataFrame(
            {
                "id": [2**53 + 1],
                "值": [float("nan")],
                "日期": [date(2026, 1, 2)],
                "文本": ["甲" * 3000],
                "选中": [True],
                "空": [None],
            }
        )
        page = preview(frame)
        row = json.loads(json.dumps(page, allow_nan=False))["rows"][0]
        self.assertEqual(row[:3], ["9007199254740993", "nan", "2026-01-02"])
        self.assertEqual(row[3], "甲" * 2047 + "…")
        self.assertIs(row[4], True)
        self.assertIsNone(row[5])
        self.assertEqual(frame[0, "id"], 2**53 + 1)
        self.assertEqual(len(frame[0, "文本"]), 3000)

    def test_invalid_page(self):
        for offset, limit in [(-1, 1), (True, 1), (0, 0), (0, 101), (0, 1.5)]:
            with (
                self.subTest(offset=offset, limit=limit),
                self.assertRaises(ValueError),
            ):
                preview(pl.DataFrame(), offset, limit)
