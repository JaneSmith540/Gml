"""分位数损失按列计算，报告和预测表保留每列对应的分位数。"""

from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.runtime.artifacts import load_data, load_report, save_data, save_report
from package.runtime.comparison import compare_reports
from package.shared._error import GmlError

from .definition import TYPE
from .execute import evaluate_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class QuantileEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "实际值": [1, 0, 5],
                "分位数_0.25": [0, 2, 4],
                "分位数_0.75": [3, 4, 1],
                "折号": [1, 2, 2],
            }
        )
        self.data.task = "quantile"
        self.data.quantiles = (0.25, 0.75)

    def test_pool_rows_then_average_the_quantile_losses(self):
        report = evaluate_table(self.data)
        self.assertEqual(report.task, "quantile")
        self.assertEqual(report.quantiles, (0.25, 0.75))
        # 两折行数不同，直接平均两折得分会得到错误的整体损失。
        self.assertAlmostEqual(report.metrics["pinball_loss_0.25"], 2 / 3)
        self.assertEqual(report.metrics["pinball_loss_0.75"], 1.5)
        self.assertAlmostEqual(report.metrics["pinball_loss"], 13 / 12)
        self.assertEqual(report.folds["pinball_loss"].to_list(), [0.375, 1.4375])
        page = preview(report)
        self.assertEqual(page["summary"], "平均分位数损失 1.083")
        self.assertIn("0.25 分位数损失", page["folds"]["columns"])
        json.dumps(page, allow_nan=False)

    def test_select_one_quantile_without_scoring_unrelated_columns(self):
        report = evaluate_table(self.data, predicted="分位数_0.75")
        self.assertEqual(report.quantiles, (0.75,))
        self.assertEqual(report.metrics, {"pinball_loss": 1.5})
        self.assertEqual(preview(report)["summary"], "0.75 分位数损失 1.5")
        for column in ("分位数_0.9", "折号"):
            with self.assertRaises(GmlError) as caught:
                evaluate_table(self.data, predicted=column)
            self.assertEqual(caught.exception.field, "predicted")
        self.data.drop_in_place("分位数_0.25")
        with self.assertRaisesRegex(GmlError, "分位数_0.25") as caught:
            evaluate_table(self.data)
        self.assertEqual(caught.exception.field, "predicted")
        selected = evaluate_table(self.data, predicted="分位数_0.75")
        self.assertEqual(selected.metrics, report.metrics)

    def test_check_all_prediction_columns_before_scoring(self):
        self.data.replace_column(2, pl.Series("分位数_0.75", [1.0, 2.0, float("inf")]))
        with self.assertRaisesRegex(GmlError, "分位数_0.75") as caught:
            evaluate_table(self.data)
        self.assertEqual(caught.exception.field, "predicted")
        self.data.replace_column(0, pl.Series("实际值", ["甲", "乙", "丙"]))
        with self.assertRaisesRegex(GmlError, "数值列") as caught:
            evaluate_table(self.data, predicted="分位数_0.25")
        self.assertEqual(caught.exception.field, "actual")

    def test_predictions_and_report_round_trip_with_their_quantiles(self):
        with TemporaryDirectory() as root:
            folder = save_data(self.data, directory=root)
            data = load_data(folder)
            self.assertEqual(data.quantiles, self.data.quantiles)
            expected = evaluate_table(self.data)
            result = load_report(save_report(evaluate_table(data), directory=root))
            self.assertEqual(result.quantiles, expected.quantiles)
            self.assertEqual(result.metrics, expected.metrics)
            assert_frame_equal(result.folds, expected.folds)
            # 说明中的分位数与实际列名不匹配时，不能悄悄改用其他列。
            meta = folder / "metadata.json"
            values = json.loads(meta.read_text("utf-8"))
            values["quantiles"] = [0.25, 0.5]
            meta.write_text(json.dumps(values), encoding="utf-8")
            with self.assertRaises(GmlError) as caught:
                load_data(folder)
            self.assertEqual(caught.exception.field, "folder")

    def test_compare_same_levels_in_any_order_but_keep_subsets_separate(self):
        report = evaluate_table(self.data)
        self.data.quantiles = (0.75, 0.25)
        nodes = {"data": {"type": "dataset.File@1"}}
        for key in ("first", "second", "single"):
            nodes[key] = {"type": TYPE, "inputs": {"data": "data"}}
        values = {
            "data": self.data,
            "first": report,
            "second": evaluate_table(self.data),
            "single": evaluate_table(self.data, predicted="分位数_0.75"),
        }
        pair, single = compare_reports({"nodes": nodes}, values)
        self.assertTrue(pair["comparable"])
        self.assertTrue(all(metric["minimize"] for metric in pair["metrics"]))
        self.assertFalse(single["comparable"])
        self.assertNotEqual(pair["taskLabel"], single["taskLabel"])
        self.assertEqual(single["rows"][0]["predicted"], "分位数_0.75")
