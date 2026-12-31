"""核对原生重要性的特征轴，以及原始验证列置换前后的表现差异。"""

from dataclasses import replace
from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import polars as pl
from polars.testing import assert_frame_equal

from ._error import GmlError
from ._error.importance import check_method
from .importance import model_importance, permutation
from .preprocessing import prepare
from .training import train


class MethodTests(unittest.TestCase):
    def test_check_method_does_not_suggest_unavailable_methods(self):
        for method, methods in (
            ("native", []),
            ("native", ["permutation"]),
            ("permutation", ["impurity"]),
            ("bad", ["coefficient", "permutation"]),
        ):
            with self.subTest(method=method, methods=methods):
                with self.assertRaises(GmlError) as caught:
                    check_method(method, {"importanceMethods": methods})
                self.assertEqual(caught.exception.field, "method")
                if method == "native":
                    self.assertEqual("置换" in caught.exception.message, bool(methods))


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class ImportanceTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {"数值": [0, 1, 2] * 4, "常量": [1] * 12, "target": ["甲", "乙", "丙"] * 4}
        )

    def test_class_axes_and_finite_weights_without_prediction(self):
        run = train(self.data, task="classification")
        with patch.object(
            run.model, "predict", side_effect=AssertionError("多余的预测")
        ):
            info = model_importance(run.fitted)
        self.assertNotIn("predictions", vars(run))
        self.assertEqual(info["importanceMethods"], ["coefficient", "permutation"])
        self.assertEqual(info["coefficients"]["classes"], run.model.classes_.tolist())
        self.assertEqual(info["coefficients"]["values"], run.model.coef_.tolist())
        self.assertEqual(info["permutationColumns"], ["数值", "常量"])
        run.model.coef_[0, 0] = float("nan")
        self.assertEqual(
            model_importance(run.fitted)["importanceMethods"], ["permutation"]
        )

        binary = train(self.data.filter(pl.col("数值") < 2), task="classification")
        weights = model_importance(binary.fitted)["coefficients"]
        self.assertEqual(weights["classes"], [binary.model.classes_[1]])
        self.assertEqual(weights["values"], binary.model.coef_.tolist())
        binary.model.sparsify()
        self.assertEqual(model_importance(binary.fitted)["coefficients"], weights)

    def test_tree_scores_preserve_non_normalized_weights(self):
        data = pl.DataFrame({"x": [0] * 19 + [1], "target": [0] * 19 + [1]})
        run = train(
            data,
            task="regression",
            algorithm="AdaBoostRegressor",
            seed=4,
            kwargs={"n_estimators": 5},
        )
        info = model_importance(run.fitted)
        self.assertEqual(info["importance"], run.model.feature_importances_.tolist())
        self.assertFalse(info["importanceIsShare"])

    def test_omit_unaligned_or_non_tabular_weights(self):
        # 三类 SVC 恰好有三组系数，但每组对应一对类别。
        svc = train(
            self.data,
            algorithm="SVC",
            task="classification",
            kwargs={"kernel": "linear"},
        )
        self.assertEqual(
            model_importance(svc.fitted)["importanceMethods"], ["permutation"]
        )
        blank = replace(svc.fitted.preprocessor, target="")
        self.assertEqual(
            model_importance(replace(svc.fitted, preprocessor=blank))[
                "importanceMethods"
            ],
            [],
        )
        text = train(
            self.data.with_columns(pl.col("数值").cast(pl.String)),
            task="classification",
            modalities=["text"],
            text_column="数值",
        )
        self.assertEqual(model_importance(text.fitted)["importanceMethods"], [])

    def test_raw_categories_are_permuted_together_and_excluded_columns_stay_out(self):
        data = self.data.with_columns(pl.col("target").alias("组=别"))
        prepared = prepare(prepare(data), exclude="数值")
        run = train(prepared, task="classification", algorithm="tree")
        info = model_importance(run.fitted)
        self.assertEqual(info["importanceMethods"], ["impurity", "permutation"])
        self.assertEqual(info["importance"], run.model.feature_importances_.tolist())
        self.assertEqual(info["permutationColumns"], ["常量", "组=别"])
        original = data.clone()
        for metric in ("accuracy", "f1_macro"):
            options = dict(metric=metric, repeats=4, seed=9)
            result = permutation(run.fitted, data, **options)
            self.assertEqual(result, permutation(run, data, **options))
            self.assertEqual(result["columns"], info["permutationColumns"])
            self.assertEqual(result["baseline"], 1)
            self.assertEqual(result["values"][0], 0)
            self.assertEqual(result["std"][0], 0)
            self.assertGreater(result["values"][1], 0)
            self.assertGreater(result["std"][1], 0)
            json.dumps(result, allow_nan=False)
        assert_frame_equal(data, original)

    def test_missing_categories_still_map_to_one_raw_column(self):
        data = pl.DataFrame({"城市": ["甲", None, "乙"] * 4, "target": [0, 1, 2] * 4})
        run = train(
            prepare(data, categorical="keep"), task="classification", algorithm="tree"
        )
        info = model_importance(run.fitted)
        self.assertEqual(len(info["importance"]), 2)
        self.assertEqual(info["permutationColumns"], ["城市"])
        result = permutation(run, data, metric="accuracy", repeats=3, seed=42)
        self.assertEqual(result["columns"], ["城市"])
        self.assertGreater(result["values"][0], 0)

    def test_regression_reuses_scaling_and_respects_metric_direction(self):
        data = pl.DataFrame({"x": [1, 2, 3], "target": [2, 4, 6]})
        other = pl.DataFrame({"x": [10, 20, 30], "target": [20, 40, 60]})
        run = train(prepare(data, minmax=True), task="regression")
        weights = model_importance(run.fitted)["coefficients"]
        self.assertEqual(weights["classes"], [])
        self.assertEqual(weights["values"], [run.model.coef_.tolist()])
        with patch.object(run.model, "fit", side_effect=AssertionError("不得重训")):
            for metric in ("rmse", "mae", "r2"):
                result = permutation(
                    run.fitted, other, metric=metric, repeats=3, seed=0
                )
                self.assertAlmostEqual(result["baseline"], 1 if metric == "r2" else 0)
                self.assertGreater(result["values"][0], 0)
        reversed_labels = other.with_columns(pl.col("target").reverse())
        result = permutation(run, reversed_labels, metric="mae", repeats=3, seed=0)
        self.assertLess(result["values"][0], 0)

    def test_reject_invalid_or_expensive_requests_before_prediction(self):
        data = pl.DataFrame({"x": [1, 2, 3], "target": [2, 4, 6]})
        fitted = train(data, task="regression").fitted
        options = dict(metric="r2", repeats=2, seed=42)
        with patch.object(fitted, "predict", side_effect=AssertionError("不得预测")):
            for table, changes, code in (
                (None, {}, "MISSING_VALIDATION"),
                (data.head(1), {}, "MISSING_VALIDATION"),
                (data.drop("target"), {}, "MISSING_TARGET"),
                (data.drop("x"), {}, "MISSING_COLUMNS"),
                (data.with_columns(target=1), {}, "UNDEFINED_R2"),
                (
                    data.with_columns(target=pl.Series([2**53, 2**53 + 1, 2**53])),
                    {},
                    "UNDEFINED_R2",
                ),
                (data.with_columns(target=None), {}, "INVALID_IMPORTANCE_TARGET"),
                (data, {"metric": "accuracy"}, "INVALID_IMPORTANCE_METRIC"),
                (data, {"repeats": 31}, "INVALID_INTEGER"),
                (data, {"seed": False}, "INVALID_INTEGER"),
            ):
                with self.subTest(code=code), self.assertRaises(GmlError) as caught:
                    permutation(fitted, table, **(options | changes))
                self.assertEqual(caught.exception.code, code)

        wide = pl.DataFrame({f"x{i}": [1, 2, 3] for i in range(70)}).with_columns(
            data["target"]
        )
        model = train(wide, task="regression", algorithm="tree").fitted
        with self.assertRaises(GmlError) as caught:
            permutation(model, wide, metric="mae", repeats=30, seed=42)
        self.assertEqual(caught.exception.code, "IMPORTANCE_TOO_LARGE")
