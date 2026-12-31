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

    def test_preview_matches_encoded_names_and_marks_unfilled_values(self):
        data = pl.DataFrame(
            {
                "金额": [None, 10],
                "城市=甲": [None, 4],
                "城市": ["甲", "乙"],
                "编号": [10, 20],
                "target": [1, 0],
            }
        )
        result = prepare_table(
            data, exclude="编号", column_rules={"金额": {"fill": "keep"}}
        )
        view = preview(result)["train"]
        before = view["before"]
        self.assertEqual(before["names"], ["金额", "城市=甲", "城市"])
        self.assertEqual(before["indices"], [0, 1, 2, 2])
        self.assertEqual(before["rows"][0], [None, None, "甲"])
        kept, filled = view["missing"]["items"]
        self.assertNotIn("filled", kept)
        self.assertEqual(filled["filled"], 4)
        json.dumps(view, allow_nan=False)

    def test_keep_categories_preserves_missing_values_but_not_unknown_levels(self):
        data = pl.DataFrame({"城市": ["甲", None, "乙"], "组": ["A", None, "A"]})
        other = pl.DataFrame({"城市": ["丙", None], "组": [None, "A"]})
        result = prepare_table(
            data, other, categorical="keep", column_rules={"组": {"fill": "constant"}}
        )
        names = ["城市=甲", "城市=乙"]
        self.assertEqual(result.train.width, 4)
        self.assertEqual(result.train[names].row(1), (None, None))
        self.assertEqual(result.train["组=（缺失）"][1], 1)
        self.assertEqual(result.valid[names].rows(), [(0, 0), (None, None)])
        self.assertNotIn("filled", preview(result)["train"]["missing"]["items"][0])
        self.assertEqual(preview(result)["valid"]["before"]["indices"], [0, 0, 1, 1])
        assert_frame_equal(result.rules.transform(other), result.valid)
        refit = result.refit(data.drop_nulls(), other)
        self.assertEqual(refit.valid[names].row(1), (None, None))

    def test_keep_only_one_category_and_all_missing_column(self):
        data = pl.DataFrame({"城市": [None, None], "组": ["甲", None]})
        result = prepare_table(data, column_rules={"城市": {"fill": "keep"}})
        self.assertEqual(result.train.columns, ["城市", "组=甲"])
        self.assertEqual(result.train.rows(), [(None, 1), (None, 1)])
        self.assertEqual(result.input_fills, {"城市": None, "组": "甲"})
        self.assertEqual(result.transform(data).rows(), result.train.rows())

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

    def test_column_rules_preserve_order_and_only_fit_training_rows(self):
        data = pl.DataFrame(
            {
                "金额": [1, 1, 7, None],
                "地区": ["甲", "乙", "乙", None],
                "数量": [10, 20, 30, None],
                "折扣": [0, 1, 2, None],
                "门店": ["南", "南", "北", None],
                "重量": [0, 0, 9, None],
            }
        )
        rules = {
            "重量": {"fill": "mean"},
            "金额": {"fill": "mean", "scaling": "minmax"},
            "折扣": {"fill": "zero", "formula": "x - mean"},
            "地区": {"fill": "constant"},
        }
        other = data.tail(1).with_columns(pl.lit(13).alias("金额"))
        result = prepare_table(data, other, standardize=False, column_rules=rules)
        self.assertEqual(result.train.columns[:4], ["金额", "数量", "折扣", "重量"])
        self.assertAlmostEqual(result.train["金额"][-1], 1 / 3)
        self.assertAlmostEqual(result.valid["金额"][0], 2)
        self.assertEqual(result.valid.row(0)[1:4], (20, -0.75, 3))
        self.assertEqual(result.valid["地区=（缺失）"][0], 1)
        self.assertEqual(result.valid["门店=南"][0], 1)
        assert_frame_equal(result.rules.transform(other), result.valid)
        rules["重量"]["fill"] = "zero"
        refit = result.refit(data.tail(3), other)
        self.assertAlmostEqual(refit.valid["金额"][0], 2)
        self.assertEqual(refit.valid.row(0)[1:4], (25, -1, 4.5))

    def test_only_transform_one_column(self):
        data = pl.DataFrame({"x": [2, None, 4], "y": [10, None, 30]})
        result = prepare_table(
            data,
            standardize=False,
            numeric="keep",
            column_rules={"x": {"fill": "zero", "scaling": "zscore"}},
        )
        expected = prepare_table(data[["x"]], numeric="zero")
        assert_frame_equal(result.train[["x"]], expected.train)
        self.assertIsNone(result.train["y"][1])
        self.assertEqual(result.train["y"][2], 30)
        custom = prepare_table(
            data,
            formula="x - min",
            column_rules={"x": {"scaling": "none", "fill": "keep"}},
        )
        self.assertIsNone(custom.train["x"][1])
        self.assertEqual(custom.train["x"][0], 2)
        self.assertEqual(custom.train["y"].to_list(), [0, 10, 20])
        kept = prepare_table(
            data, numeric="keep", column_rules={"x": {"formula": "x - mean"}}
        )
        self.assertEqual(kept.train["x"].to_list(), [-1, None, 1])

    def test_unfilled_empty_column_requires_no_scaling(self):
        data = pl.DataFrame({"金额": [None, float("nan")]})
        with self.assertRaisesRegex(GmlError, "金额"):
            prepare_table(data, numeric="keep")
        other = pl.DataFrame({"金额": [5]})
        kept = prepare_table(data, other, numeric="keep", standardize=False)
        self.assertEqual(kept.train["金额"].null_count(), 2)
        self.assertEqual(kept.valid["金额"][0], 5)

    def test_invalid_column_rules(self):
        data = pl.DataFrame({"编号": [0], "x": [1], "城市": ["甲"], "target": [2]})
        for rules in (
            [],
            {"不存在": {}},
            {"编号": {}},
            {"target": {}},
            {"城市": {"scaling": "zscore"}},
            {"城市": {"fill": "median"}},
            {"x": {"fill": "constant"}},
            {"x": None},
            {"x": {"method": "mean"}},
            {"x": {"scaling": "bad"}},
            {"x": {"scaling": "none", "formula": "x"}},
            {"x": {"formula": "x / 0"}},
            {"x": {"formula": "abs(x)"}},
        ):
            with self.subTest(rules=rules), self.assertRaises(GmlError) as caught:
                prepare_table(data, exclude="编号", column_rules=rules)
            self.assertEqual(caught.exception.field, "column_rules")
            if rules:
                self.assertIn(next(iter(rules)), str(caught.exception))

    def test_missing_features_identify_the_input(self):
        with self.assertRaisesRegex(GmlError, "日期") as caught:
            prepare_table(pl.DataFrame({"日期": ["昨天"]}), pl.DataFrame({"x": [1]}))
        self.assertEqual(caught.exception.port, "other")
        self.assertEqual(caught.exception.details["missing"], ["日期"])
