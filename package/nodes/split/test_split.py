"""检查切片内容、行号、分层抽样和分页预览。"""

from importlib.util import find_spec
from inspect import signature
import json
import unittest

import polars as pl

from package.shared._error import GmlError

from .definition import SPEC, TYPE
from .execute import split_table
from .preview import preview


class SplitTests(unittest.TestCase):
    def test_ports_and_defaults(self):
        self.assertEqual(TYPE, "table.Split@1")
        self.assertEqual(SPEC["outputs"], {"first": "Frame", "second": "Frame"})
        defaults = {
            k: p.default
            for k, p in signature(split_table).parameters.items()
            if k != "data"
        }
        self.assertEqual({k: v["default"] for k, v in SPEC["params"].items()}, defaults)

    def test_explain_invalid_options(self):
        data = pl.DataFrame({"x": range(6), "类别": ["甲", "乙"] * 3})
        for field, value in (
            ("method", "random"),
            ("task", "none"),
            ("seed", True),
            ("test_size", float("nan")),
            ("test_size", 1),
            ("test_size", -1),
            ("target", "不存在"),
            ("exclude", "未知列"),
            ("exclude", "x,类别"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(GmlError) as caught:
                    split_table(data, **{field: value})
                self.assertEqual(caught.exception.field, field)
        with self.assertRaisesRegex(GmlError, "目标列"):
            split_table(data, target="类别", exclude="类别")
        with self.assertRaisesRegex(GmlError, "两行"):
            split_table(data.head(1))

    def test_explain_infeasible_stratification(self):
        data = pl.DataFrame({"x": range(9), "标签": ["甲", "乙", "丙"] * 3})
        with self.assertRaises(GmlError) as caught:
            split_table(data, target="标签", test_size=0.2)
        self.assertEqual(caught.exception.field, "test_size")
        self.assertEqual(caught.exception.details["classes"], 3)
        with self.assertRaisesRegex(GmlError, "每类"):
            split_table(data.head(4), target="标签")
        with self.assertRaisesRegex(GmlError, "缺失"):
            split_table(pl.DataFrame({"标签": [0, None, 1, 1]}), target="标签")


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class SliceTests(unittest.TestCase):
    def test_second_split_preserves_original_ids(self):
        data = pl.DataFrame({"原行号": range(1, 31), "*": range(30)})
        first = split_table(data)
        self.assertEqual((first.first.height, first.second.height), (24, 6))
        again = split_table(first.second, test_size=0.5)
        ids = []
        for frame in (first.first, again.first, again.second):
            self.assertEqual(frame.columns, data.columns)
            self.assertEqual(frame.row_ids.to_list(), frame["原行号"].to_list())
            ids.extend(frame.row_ids.to_list())
        self.assertEqual(sorted(ids), list(range(1, 31)))

    def test_classification_matches_sklearn_and_keeps_column_order(self):
        from sklearn.model_selection import train_test_split

        data = pl.DataFrame({"x": range(20), "count": [0, 1] * 10, "移除": range(20)})
        expected = train_test_split(
            range(20), test_size=4, random_state=7, stratify=data["count"].to_numpy()
        )
        result = split_table(data, target="count", exclude="移除", seed=7)
        for frame, ids in zip((result.first, result.second), expected):
            self.assertEqual(frame.columns, ["x", "count"])
            self.assertEqual(frame["x"].to_list(), ids)
        self.assertEqual(result.second["count"].sum(), 2)
        self.assertIn("移除", data.columns)

    def test_regression_and_preview(self):
        data = pl.DataFrame({"x": range(20), "值": [n / 10 for n in range(20)]})
        result = split_table(data, target="值")
        page = preview(result, offset=1, limit=2)
        json.dumps(page, allow_nan=False)
        for key in ("first", "second"):
            frame = getattr(result, key)
            self.assertEqual(page[key]["total"], frame.height)
            self.assertEqual(
                page[key]["rows"], [list(r) for r in frame.slice(1, 2).rows()]
            )
