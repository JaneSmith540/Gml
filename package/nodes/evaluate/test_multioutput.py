"""多目标回归逐列评分。对比和工件都按目标名识别分数。"""

from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.runtime.artifacts import load_report, save_report
from package.runtime.comparison import compare_reports
from package.shared._error import GmlError

from .definition import TYPE
from .execute import evaluate_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class MultioutputEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "实际_制冷": [10, 10, 12, 16],
                "实际_供暖_主": [1, 2, 3, 4],
                "预测_供暖_主": [1, 2, 3, 8],
                "预测_制冷": [9, 11, 13, 17],
                "折号": [1, 1, 2, 2],
            }
        )
        self.data.task = "multioutput"
        self.data.labels = ("供暖_主", "制冷")

    def test_pool_rows_then_average_targets_not_squared_errors(self):
        result = evaluate_table(self.data)
        self.assertEqual(result.labels, self.data.labels)
        self.assertEqual(result.metrics["rmse_供暖_主"], 2.0)
        self.assertEqual(result.metrics["rmse_制冷"], 1.0)
        self.assertEqual(result.metrics["rmse"], 1.5)
        self.assertEqual(result.metrics["mae"], 1.0)
        self.assertAlmostEqual(result.metrics["r2"], (-2.2 + 5 / 6) / 2)
        # 第一折的制冷实际值相同。供暖仍有得分，整体 R² 不省略制冷后重算。
        self.assertEqual(result.folds["r2_供暖_主"][0], 1.0)
        self.assertIsNone(result.folds["r2_制冷"][0])
        self.assertIsNone(result.folds["r2"][0])
        self.assertIsNotNone(result.folds["r2"][1])
        page = preview(result)
        self.assertEqual(page["summary"], "平均 RMSE 1.5")
        self.assertIn("供暖_主 · MAE", page["folds"]["columns"])
        self.assertIn({"label": "制冷 · RMSE", "value": 1.0}, page["stats"])
        json.dumps(page, allow_nan=False)

    def test_require_all_numeric_pairs_or_select_one_target_explicitly(self):
        with self.assertRaisesRegex(GmlError, "目标信息"):
            evaluate_table(self.data.clone(), task="multioutput")
        with self.assertRaisesRegex(GmlError, "改选「回归」"):
            evaluate_table(self.data, predicted="预测_制冷")
        single = evaluate_table(
            self.data, task="regression", actual="实际_制冷", predicted="预测_制冷"
        )
        self.assertEqual(single.metrics["rmse"], 1.0)
        self.assertEqual(single.labels, ())
        for value in ("2", True, None, float("inf")):
            self.data.replace_column(3, pl.Series("预测_制冷", [value] * 4))
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(GmlError, "预测_制冷") as caught,
            ):
                evaluate_table(self.data)
            self.assertEqual(caught.exception.field, "predicted")
        self.data.drop_in_place("实际_供暖_主")
        with self.assertRaisesRegex(GmlError, "实际_供暖_主"):
            evaluate_table(self.data)

    def test_report_persists_metrics_and_rejects_different_targets(self):
        report = evaluate_table(self.data)
        with TemporaryDirectory() as root:
            folder = save_report(report, directory=root)
            loaded = load_report(folder)
            self.assertEqual(loaded.labels, report.labels)
            self.assertEqual(loaded.metrics, report.metrics)
            assert_frame_equal(loaded.folds, report.folds)
            meta = folder / "metadata.json"
            values = json.loads(meta.read_text("utf-8"))
            values["labels"] = ["供暖_主", "用电"]
            meta.write_text(json.dumps(values), encoding="utf-8")
            with self.assertRaisesRegex(GmlError, "多目标回归评估指标"):
                load_report(folder)

    def test_compare_matches_targets_by_name_in_any_order(self):
        first = evaluate_table(self.data)
        self.data.labels = tuple(reversed(self.data.labels))
        other = self.data.rename({"实际_制冷": "实际_用电", "预测_制冷": "预测_用电"})
        other.task, other.labels = "multioutput", ("供暖_主", "用电")
        nodes = {"a": {"type": "dataset.File@1"}, "b": {"type": "dataset.File@1"}}
        for key, source in (("r1", "a"), ("r2", "a"), ("r3", "b")):
            nodes[key] = {"type": TYPE, "inputs": {"data": source}}
        values = {
            "a": self.data,
            "b": other,
            "r1": first,
            "r2": evaluate_table(self.data),
            "r3": evaluate_table(other),
        }
        pair, single = compare_reports({"nodes": nodes}, values)
        self.assertTrue(pair["comparable"])
        self.assertFalse(single["comparable"])
        self.assertEqual(pair["rows"][0]["metrics"], pair["rows"][1]["metrics"])
        self.assertEqual(
            [m["minimize"] for m in pair["metrics"]], [True, True, False] * 3
        )
