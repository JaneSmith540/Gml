"""两张表分别处理，确认新表不会改变第一张表学到的规则。"""

from importlib.util import find_spec
from inspect import signature
import json
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError
from .definition import SPEC
from .execute import prepare_table
from .preview import preview


class PrepareSettingsTests(unittest.TestCase):
    def test_defaults(self):
        defaults = {
            key: param.default
            for key, param in signature(prepare_table).parameters.items()
            if key not in SPEC["inputs"]
        }
        self.assertEqual(
            defaults, {key: item["default"] for key, item in SPEC["params"].items()}
        )
        self.assertEqual(SPEC["optionalInputs"], ["other"])

    def test_invalid_settings(self):
        for field, value in (
            ("target", "未知"),
            ("exclude", "未知"),
            ("exclude", "x"),
            ("numeric", "bad"),
            ("categorical", 1),
            ("standardize", 0),
            ("minmax", "true"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(GmlError) as caught:
                    prepare_table(
                        pl.DataFrame({"x": [1], "target": [1]}), **{field: value}
                    )
                self.assertEqual(caught.exception.field, field)


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class PrepareTests(unittest.TestCase):
    def test_missing_preview_uses_training_fills_before_scaling_and_encoding(self):
        from package.shared.rows import take_rows

        data = pl.DataFrame(
            {
                "编号": [1, 2, None],
                "x": [1.0, 5.0, float("nan")],
                "组": ["甲", "甲", "乙"],
                "target": [1, 0, None],
            }
        )
        other = pl.DataFrame({"x": [900.0, None], "组": ["乙", None]})
        other = take_rows(other, [1, 0], columns=other.columns)
        result = prepare_table(data, other, exclude="编号")
        page = preview(result)
        self.assertEqual(
            page["train"]["missing"]["items"],
            [{"position": 3, "column": "x", "kind": "NaN", "filled": 3.0}],
        )
        self.assertEqual(page["valid"]["rowIds"], [2, 1])
        self.assertEqual(
            page["valid"]["missing"]["items"],
            [
                {
                    "position": 1,
                    "rowId": 2,
                    "column": "x",
                    "kind": "空值",
                    "filled": 3.0,
                },
                {
                    "position": 1,
                    "rowId": 2,
                    "column": "组",
                    "kind": "空值",
                    "filled": "甲",
                },
            ],
        )
        self.assertEqual(result.valid["x"][0], 0.0)
        self.assertEqual(
            preview(prepare_table(result))["valid"]["missing"], page["valid"]["missing"]
        )
        json.dumps(page, allow_nan=False)

    def test_no_leak_and_unknown_categories(self):
        data = pl.DataFrame(
            {
                "编号": [1, 2, 3],
                "x": [1.0, 3.0, None],
                "组": ["甲", "乙", None],
                "target": [0, 1, 0],
            }
        )
        other = pl.DataFrame({"组": ["未知", "甲"], "x": [101.0, None]})
        result = prepare_table(data, other, exclude="编号", minmax=True)
        self.assertEqual(result.train.width, 3)
        self.assertNotIn("target", result.train.columns)
        self.assertNotIn("编号", result.train.columns)
        self.assertEqual(result.train["x"].to_list(), [0.0, 1.0, 0.5])
        self.assertEqual(result.valid.row(0), (50.0, 0.0, 0.0))
        self.assertEqual(result.valid["x"][1], 0.5)
        assert_frame_equal(result.transform(other), result.valid)
        page = preview(result, offset=1, limit=1)
        json.dumps(page, allow_nan=False)
        self.assertEqual(page["valid"]["rows"], [list(result.valid.row(1))])
        self.assertEqual(page["train"]["total"], 3)

    def test_refit_relearns_every_stage(self):
        data = pl.DataFrame({"x": [1, 3], "y": [0, 1]})
        first = prepare_table(data, target="y", standardize=False)
        second = prepare_table(first, minmax=True)
        self.assertEqual(second.target, "y")
        self.assertIs(second.data, data)
        self.assertIsNone(second.valid)
        later = pl.DataFrame({"x": [3, 9], "y": [1, 0]})
        self.assertEqual(second.transform(later)["x"].to_list(), [1.0, 4.0])
        new = second.refit(later, data)
        self.assertEqual(new.train["x"].to_list(), [0.0, 1.0])
        self.assertAlmostEqual(new.valid["x"][0], -1 / 3)
        self.assertEqual(first.train["x"].to_list(), [1.0, 3.0])
        with self.assertRaises(GmlError):
            prepare_table(first, target="x")

    def test_fill_options_and_literal_column_names(self):
        data = pl.DataFrame(
            {"*": [1.0, 5.0, float("nan")], "组": ["（缺失）", None, "甲"]}
        )
        result = prepare_table(
            data, numeric="mean", categorical="constant", standardize=False
        )
        self.assertEqual(result.train["*"].to_list(), [1.0, 5.0, 3.0])
        self.assertEqual(result.train.width, 4)
        self.assertNotEqual(result.train.row(0)[1:], result.train.row(1)[1:])
        zero = prepare_table(data, numeric="zero", standardize=False)
        self.assertEqual(zero.train["*"][2], 0.0)

    def test_formula_uses_filled_training_columns_and_refits(self):
        data = pl.DataFrame(
            {"x": [1, 3, None], "y": [10, 10, 40], "组": ["甲", "乙", "甲"]}
        )
        other = pl.DataFrame({"x": [5, None], "y": [70, 10], "组": ["乙", "丙"]})
        result = prepare_table(data, other, formula="(x - mean) / std")
        expected = prepare_table(data, other)
        assert_frame_equal(result.train, expected.train)
        assert_frame_equal(result.valid, expected.valid)
        custom = prepare_table(
            data, other, formula="2 * (x - median) / (max - min) - 1"
        )
        self.assertEqual(custom.valid["x"].to_list(), [2, -1])
        self.assertEqual(custom.valid["y"].to_list(), [3, -1])
        later = prepare_table(data, formula="x - mean").refit(other, data)
        self.assertEqual(later.valid["y"].to_list(), [-30, -30, 0])

    def test_formula_rejects_invalid_and_non_finite_results(self):
        data = pl.DataFrame({"x": [2, 2]})
        for formula in (
            "",
            1,
            "x +",
            "x + missing",
            "x.mean()",
            "x[0]",
            "abs(x)",
            "x ** 2",
            "x / std",
            "x / (max - min)",
            "x * 1e309",
            "x * 1e308",
            "x" * 257,
        ):
            with self.subTest(formula=formula), self.assertRaises(GmlError) as caught:
                prepare_table(data, formula=formula)
            self.assertEqual(caught.exception.field, "formula")
        with self.assertRaisesRegex(GmlError, "数值列"):
            prepare_table(pl.DataFrame({"组": ["甲", "乙"]}), formula="x - mean")
        result = prepare_table(data, formula="(x - mean) / (std + 1e-8)")
        self.assertEqual(result.train["x"].to_list(), [0, 0])

    def test_wide_table_with_few_rows_is_allowed(self):
        data = pl.DataFrame({str(i): [1, 2] for i in range(2050)})
        self.assertEqual(prepare_table(data).train.shape, data.shape)

    def test_missing_features_identify_the_input(self):
        with self.assertRaisesRegex(GmlError, "日期") as caught:
            prepare_table(pl.DataFrame({"日期": ["昨天"]}), pl.DataFrame({"x": [1]}))
        self.assertEqual(caught.exception.port, "other")
        self.assertEqual(caught.exception.details["missing"], ["日期"])
