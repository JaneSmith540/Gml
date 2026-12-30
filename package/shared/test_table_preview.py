"""表格预览只负责显示，不更改内核里的原始数据。"""

from datetime import date
import json
import unittest

import polars as pl

from .table_preview import column_stats, preview


class TablePreviewTests(unittest.TestCase):
    def test_large_table_stats_keep_only_requested_rows_and_columns(self):
        frame = pl.DataFrame(
            {
                "编号": range(100000),
                "价格": [1.0] * 99997 + [5.0, None, float("nan")],
                "城市": ["甲"] * 99999 + ["乙"],
            }
        )
        first = preview(frame)
        self.assertEqual(len(first["rows"]), 25)
        self.assertEqual(
            [i["position"] for i in first["missing"]["items"]], [99999, 100000]
        )
        self.assertEqual(preview(frame, 99975)["rows"][-1][0], 99999)
        price, city = column_stats(frame, ["价格", "城市"])
        self.assertEqual((price["unique"], price["missing"]), (2, 2))
        self.assertEqual(sum(price["bins"]), 99998)
        self.assertEqual(city["top"], [["甲", 99999], ["乙", 1]])
        json.dumps([first, price, city], allow_nan=False)

    def test_missing_cells_are_paged_by_column_across_the_whole_table(self):
        frame = pl.DataFrame(
            {
                "数学": [
                    None if i == 983 else float("nan") if i == 997 else 80.0
                    for i in range(1, 1001)
                ],
                "备注": ["nan"] * 982 + [None] + [""] * 17,
                "上限": [float("inf")] * 1000,
            }
        )
        page = preview(frame, limit=2)
        self.assertEqual(page["stats"][-1]["value"], 3)
        self.assertEqual([p["nulls"] for p in page["profiles"]], [2, 1, 0])
        self.assertEqual(page["missing"]["total"], 3)
        self.assertEqual(
            page["missing"]["items"],
            [
                {"column": "数学", "position": 983, "kind": "空值"},
                {"column": "数学", "position": 997, "kind": "NaN"},
            ],
        )
        self.assertEqual(
            preview(frame, 2, 2)["missing"]["items"],
            [{"column": "备注", "position": 983, "kind": "空值"}],
        )
        self.assertEqual(preview(frame, 975)["missing"]["items"], [])
        self.assertNotIn("missing", preview(frame.head(25)))

    def test_more_missing_cells_than_rows(self):
        frame = pl.DataFrame({"*": [None] * 16, "列": [None] * 16})
        page = preview(frame, 25)
        self.assertEqual(page["total"], 16)
        self.assertEqual(page["missing"]["total"], 32)
        self.assertEqual(len(page["missing"]["items"]), 7)
        self.assertEqual(page["missing"]["items"][0]["position"], 10)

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
