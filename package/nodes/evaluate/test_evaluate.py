"""指标使用所有预测行，各折单独计算。"""

from importlib.util import find_spec
from inspect import signature
import json
import unittest
from unittest.mock import patch

import polars as pl

from package.shared._error import GmlError
from package.shared.ml.metrics import TASK_METRICS

from .definition import SPEC, TYPE
from .execute import Report, evaluate_table
from .preview import preview


class EvaluationInputTests(unittest.TestCase):
    def test_definition_matches_call(self):
        self.assertEqual(TYPE, "table.Evaluate@1")
        self.assertEqual(SPEC["inputs"], {"data": "Frame"})
        defaults = {
            k: p.default
            for k, p in signature(evaluate_table).parameters.items()
            if k != "data"
        }
        self.assertEqual({k: p["default"] for k, p in SPEC["params"].items()}, defaults)

    def test_unsupported_task_cannot_use_regression_scores(self):
        data = pl.DataFrame({"实际值": [1.5], "预测值": [4.0]})
        with self.assertRaises(GmlError) as caught:
            evaluate_table(data, task="ranking")
        self.assertEqual(caught.exception.field, "task")
        with self.assertRaises(GmlError):
            preview(Report("ranking", {"rmse": 2.5}, pl.DataFrame()))

    def test_input_errors_keep_the_field(self):
        for data, field in (
            ({"预测值": [0]}, "actual"),
            ({"实际值": [0]}, "predicted"),
            ({"实际值": [0, None], "预测值": [0, 1]}, "actual"),
            ({"实际值": [0], "预测值": [float("inf")]}, "predicted"),
            ({"实际值": [0], "预测值": [0], "折号": [None]}, None),
        ):
            with self.subTest(data=data):
                with self.assertRaises(GmlError) as caught:
                    evaluate_table(pl.DataFrame(data))
                self.assertEqual(caught.exception.field, field)
                self.assertEqual(caught.exception.port, "data")


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class EvaluationTests(unittest.TestCase):
    def test_classification_pools_all_rows_before_scoring(self):
        data = pl.DataFrame(
            {
                "标签": ["猫", "狗", "狗", "猫"],
                "猜测": ["猫", "狗", "狗", "狗"],
                "折号": [2, 2, 2, 1],
            }
        )
        result = evaluate_table(data, actual="标签", predicted="猜测")
        self.assertEqual(result.task, "classification")
        self.assertEqual(result.metrics["accuracy"], 0.75)
        self.assertAlmostEqual(result.metrics["precision_macro"], 5 / 6)
        self.assertAlmostEqual(result.metrics["recall_macro"], 3 / 4)
        self.assertAlmostEqual(result.metrics["f1_macro"], (2 / 3 + 4 / 5) / 2)
        self.assertEqual(result.folds["accuracy"].to_list(), [0.0, 1.0])
        page = preview(result, offset=1, limit=1)
        self.assertEqual(page["summary"], "准确率 75.00%")
        self.assertEqual(
            page["confusionMatrix"],
            {"labels": ["狗", "猫"], "counts": [[2, 0], [1, 1]]},
        )
        self.assertCountEqual(result.metrics, TASK_METRICS["classification"])
        self.assertEqual(page["folds"]["total"], 2)
        self.assertEqual(page["folds"]["rows"][0][:3], [2, 3, 1.0])
        self.assertEqual(page["stats"][0], {"label": "准确率", "value": 0.75})
        json.dumps(page, allow_nan=False)

    def test_single_class_has_one_cell(self):
        data = pl.DataFrame({"实际值": ["猫"] * 3, "预测值": ["猫"] * 3})
        self.assertEqual(
            preview(evaluate_table(data))["confusionMatrix"],
            {"labels": ["猫"], "counts": [[3]]},
        )

    def test_matrix_limit_counts_predicted_only_classes_before_allocation(self):
        actual = list(range(50)) * 3
        data = pl.DataFrame({"实际值": actual, "预测值": actual})
        matrix = evaluate_table(data, task="classification").confusion_matrix
        self.assertEqual(len(matrix["labels"]), 50)
        self.assertEqual(matrix["counts"][49][49], 3)

        data = pl.DataFrame({"实际值": actual, "预测值": [*actual[:-1], 50]})
        with patch("sklearn.metrics.confusion_matrix") as compute:
            result = evaluate_table(data, task="classification")
            compute.assert_not_called()
        self.assertEqual(result.confusion_matrix, {"classCount": 51})
        self.assertAlmostEqual(result.metrics["accuracy"], 149 / 150)

    def test_regression_uses_model_task_and_keeps_undefined_r2_empty(self):
        data = pl.DataFrame(
            {"实际值": [0, 1, 1], "预测值": [1, 1, 0], "折号": [1, 2, 2]}
        )
        data.task = "regression"
        result = evaluate_table(data)
        self.assertAlmostEqual(result.metrics["mae"], 2 / 3)
        self.assertAlmostEqual(result.metrics["rmse"], (2 / 3) ** 0.5)
        self.assertAlmostEqual(result.metrics["r2"], -2.0)
        self.assertCountEqual(result.metrics, TASK_METRICS["regression"])
        self.assertNotIn("confusionMatrix", preview(result))
        self.assertEqual(preview(result)["summary"], "均方根误差 0.8165")
        self.assertEqual(result.folds.columns, ["折号", "行数", "mae", "rmse", "r2"])
        self.assertEqual(result.folds["r2"].to_list(), [None, None])
        self.assertEqual(
            evaluate_table(data, task="classification").task, "classification"
        )
        json.dumps(preview(result), allow_nan=False)

    def test_no_folds_and_one_row(self):
        result = evaluate_table(pl.DataFrame({"实际值": [1.5], "预测值": [4.0]}))
        self.assertEqual(result.metrics, {"mae": 2.5, "rmse": 2.5, "r2": None})
        self.assertEqual(preview(result)["folds"]["total"], 0)

    def test_classification_needs_labels(self):
        with self.assertRaisesRegex(GmlError, "概率"):
            evaluate_table(pl.DataFrame({"实际值": [0, 1], "预测值": [0.2, 0.8]}))

    def test_overflow_has_a_finite_range_hint(self):
        with self.assertRaisesRegex(GmlError, "数值范围"):
            evaluate_table(pl.DataFrame({"实际值": [0.5], "预测值": [1e300]}))
