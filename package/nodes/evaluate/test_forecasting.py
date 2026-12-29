"""时间序列的评估与对比需要保留预测时点和序列标识。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.nodes.select.execute import select_columns
from package.nodes.train.definition import TYPE as FIT
from package.runtime.artifacts import load_data, load_report, save_data, save_report
from package.runtime.comparison import compare_reports
from package.runtime.objects import ObjectStore
from package.runtime.preview import preview_result, result_table
from package.shared._error import GmlError
from package.shared.rows import head
from package.shared.training import TrainingResult

from .definition import TYPE
from .execute import evaluate_table


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class ForecastEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "原行号": [11, 12, 13, 14],
                "门店": ["甲", "乙", "甲", "乙"],
                "日期": [6, 6, 7, 7],
                "实际值": [2, 2, 4, 6],
                "预测值": [1, 3, 4, 8],
                "折号": [1, 1, 2, 2],
            }
        )
        self.data.task = "forecasting"
        self.data.time_column = "日期"
        self.data.series_column = "门店"

    def test_numeric_scores_and_folds_survive_save(self):
        result = evaluate_table(self.data)
        self.assertEqual(result.task, "forecasting")
        self.assertEqual(result.metrics["mae"], 1.0)
        self.assertAlmostEqual(result.metrics["rmse"], 1.5**0.5)
        self.assertAlmostEqual(result.metrics["r2"], 1 - 6 / 11)
        self.assertIsNone(result.folds["r2"][0])
        self.assertEqual(result.folds["r2"][1], -1.0)
        with TemporaryDirectory() as root:
            folder = save_report(result, directory=root)
            loaded = load_report(folder)
            self.assertEqual(loaded.task, "forecasting")
            self.assertEqual(loaded.metrics, result.metrics)
            assert_frame_equal(loaded.folds, result.folds)
            (folder / "metrics.json").write_text('{"accuracy":1.0}', encoding="utf-8")
            with self.assertRaisesRegex(GmlError, "时间序列预测评估指标"):
                load_report(folder)

    def test_require_numeric_pairs_and_explain_missing_actual(self):
        for name in ("实际值", "预测值"):
            frame = head(self.data, 2)
            frame.replace_column(frame.columns.index(name), pl.Series(name, ["1", "2"]))
            with self.subTest(name=name), self.assertRaisesRegex(GmlError, name):
                evaluate_table(frame)
        self.data.drop_in_place("实际值")
        with self.assertRaisesRegex(GmlError, "实际值.*验证"):
            evaluate_table(self.data)

    def test_keys_survive_folds_columns_and_object_store(self):
        page = preview_result(self.data, offset=1, limit=1, fold=2)
        self.assertEqual(page["tables"][0]["rows"], [[14, "乙", 7, 6, 8, 2]])
        fold = result_table(self.data, table="table", fold=2)
        self.assertEqual(fold.height, 2)
        pairs = [
            ["日期", "日"],
            ["门店", "店"],
            ["实际值", "实际值"],
            ["预测值", "预测值"],
        ]
        selected = select_columns(fold, columns={"pairs": pairs})
        with TemporaryDirectory() as root:
            folder = save_data(head(selected.clone(), 2), directory=root)
            table = load_data(folder)
            store = ObjectStore(Path(root) / "objects")
            graph = {"nodes": {"source": {"type": "dataset.File@1"}}}
            store.record(graph, {"source": table})
            restored = store.read("data", store.list()[0]["id"])
            self.assertEqual(
                (restored.time_column, restored.series_column), ("日", "店")
            )
            self.assertEqual(evaluate_table(restored).task, "forecasting")
            assert_frame_equal(restored, selected)
            meta = folder / "metadata.json"
            values = json.loads(meta.read_text("utf-8"))
            values["series_column"] = "不存在"
            meta.write_text(json.dumps(values), encoding="utf-8")
            with self.assertRaisesRegex(GmlError, "序列标识列"):
                load_data(folder)

    def _compare(self, first, other):
        nodes = {"source": {"type": "dataset.File@1"}}
        values = {}
        for key, frame in (("a", first), ("b", other)):
            nodes[key] = {"type": FIT, "inputs": {"data": "source"}}
            output, report = f"{key}.predictions", f"{key}_scores"
            nodes[report] = {"type": TYPE, "inputs": {"data": output}}
            values[key] = TrainingResult(
                SimpleNamespace(target="销量"),
                None,
                "forecasting",
                "NaiveForecaster",
                "gml",
            )
            values[output] = frame
            values[report] = evaluate_table(frame)
        (group,) = compare_reports({"nodes": nodes}, values)
        return group["comparable"]

    def test_comparison_requires_same_dates_and_series(self):
        self.assertTrue(self._compare(self.data, self.data))
        for name in ("日期", "门店"):
            frame = head(self.data, 4)
            frame.replace_column(frame.columns.index(name), frame[name].reverse())
            with self.subTest(name=name):
                self.assertFalse(self._compare(self.data, frame))
            # 两张表同时删掉关键列，仍不能把它们当作同一批样本。
            pairs = [[col, col] for col in self.data.columns if col != name]
            missing = select_columns(self.data, columns={"pairs": pairs})
            self.assertEqual(missing.time_column, "")
            self.assertFalse(self._compare(missing, missing))

    def test_single_series_needs_only_the_time_column(self):
        series = self.data[::2].drop("门店", "折号")
        series.task, series.time_column, series.series_column = (
            "forecasting",
            "日期",
            "",
        )
        selected = select_columns(
            series,
            columns={
                "pairs": [["日期", "日"], ["实际值", "实际值"], ["预测值", "预测值"]]
            },
        )
        self.assertTrue(self._compare(selected, selected))
        self.assertEqual((selected.time_column, selected.series_column), ("日", ""))
