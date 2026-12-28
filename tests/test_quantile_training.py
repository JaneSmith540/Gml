"""分位数任务在工作流、逐折预测和保存模型中的行为。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.runtime.engine import WorkflowSession
from package.runtime.objects import ObjectStore
from package.runtime.preview import preview_result, result_table
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError
from package.shared.ml.tasks import normalize_quantiles
from package.shared.rows import changed_columns, head
from package.shared.training import train


class QuantileParameterTests(unittest.TestCase):
    def test_invalid_levels(self):
        for value in (
            0,
            1,
            -0.1,
            1.1,
            float("nan"),
            float("inf"),
            False,
            "0.5",
            [],
            [0.5, 0.5],
            [0.5, []],
            [None],
            {},
        ):
            with self.subTest(value=value), self.assertRaises(GmlError) as caught:
                normalize_quantiles(value)
            self.assertEqual(caught.exception.field, "kwargs.quantile")


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class QuantileTrainingTests(unittest.TestCase):
    def test_csv_definition_roundtrip_and_fold_views(self):
        from tests.test_cross_validation import workflow

        graph = workflow(
            {"type": "dataset.File@1", "params": {"file": "配送.csv"}},
            method="kfold",
            folds=3,
            target="耗时",
            task="regression",
        )
        nodes = graph["nodes"]
        nodes["model"] = {
            "type": "model.Define@1",
            "params": {
                "algorithm": "QuantileRegressor",
                "kwargs": {"quantile": [0.9, 0.5], "alpha": 0.01},
            },
        }
        nodes["fit"]["inputs"]["definition"] = "model"
        nodes["fit"]["params"] = {"task": "quantile"}
        nodes["predict"]["inputs"]["data"] = "fit.predictions"
        graph = json.loads(json.dumps(graph))
        self.assertEqual(parse_python(generate_python(graph)), graph)
        with TemporaryDirectory() as folder:
            (Path(folder) / "配送.csv").write_text(
                "距离,耗时\n" + "".join(f"{i},{2 * i + i % 3}\n" for i in range(24)),
                encoding="utf-8",
            )
            session = WorkflowSession(directory=folder)
            report = session.run(graph, target="report")
            self.assertEqual(report.task, "quantile")
            self.assertEqual(report.folds.height, 3)
            self.assertEqual(report.quantiles, (0.9, 0.5))
            info = session.cached_columns(graph, "fit.predictions")
            self.assertEqual(info["quantileColumns"], ["分位数_0.9", "分位数_0.5"])
            store = ObjectStore(Path(folder) / "objects")
            store.record(graph, session.last_values)
            prediction = next(
                item for item in store.list() if item["output"] == "fit.predictions"
            )
            mirrored = store.read("data", prediction["id"])
            self.assertEqual(evaluate_table(mirrored).metrics, report.metrics)
            table = session.run(graph, target="predict")
            self.assertEqual(table["原行号"].to_list(), list(range(1, 25)))
            part = result_table(table, table="table", fold=2)
            self.assertEqual(part.height, 8)
            self.assertEqual(part.quantiles, (0.9, 0.5))
            self.assertEqual(preview_result(report, fold=2)["fold"], 2)
            subset = changed_columns(table, table.select("实际值", "分位数_0.9"))
            self.assertEqual(head(subset.clone(), 2).quantiles, (0.9,))
            graph["nodes"]["model"]["params"]["kwargs"]["quantile"] = 0.25
            self.assertIsNone(session.cached_columns(graph, "fit.predictions"))
            updated = session.run(graph, target="report")
            self.assertEqual(updated.quantiles, (0.25,))
            self.assertIn("prep", session.reused)
            self.assertIn("fit", session.executed)

    def test_saved_model_predicts_one_column_per_level_and_preserves_ids(self):
        frame = pl.DataFrame({"x": range(18), "target": [i % 5 for i in range(18)]})
        fitted = train(
            frame, task="quantile", kwargs={"quantile": [0.1, 0.5, 0.9]}
        ).fitted
        new = pl.DataFrame({"订单": ["001", "005"], "x": [8, 10]})
        expected = infer_table(new, fitted, id_column="订单")
        self.assertEqual(
            expected.columns, ["订单", "分位数_0.1", "分位数_0.5", "分位数_0.9"]
        )
        with TemporaryDirectory() as folder:
            saved = save_model(fitted, directory=folder)
            restored = load_model(saved)
            self.assertTrue(
                infer_table(new, restored, id_column="订单").equals(expected)
            )
        with self.assertRaisesRegex(GmlError, "重名"):
            infer_table(
                new.rename({"订单": "分位数_0.5"}), fitted, id_column="分位数_0.5"
            )

    def test_default_median_and_incompatible_inputs(self):
        frame = pl.DataFrame({"x": range(12), "target": range(12)})
        result = train(frame, task="quantile", oof_folds=3)
        self.assertEqual(result.model_id, "QuantileRegressor")
        self.assertEqual(result.predictions.quantiles, (0.5,))
        self.assertEqual(result.predictions.height, 12)
        with self.assertRaisesRegex(GmlError, "分位数"):
            define_model(algorithm="QuantileRegressor", kwargs={"quantile": [0, 0.9]})
        with self.assertRaisesRegex(GmlError, "数值目标"):
            train(frame.with_columns(pl.col("target").cast(pl.String)), task="quantile")
        for name in ("tree", "forest", "LinearRegression", "RandomForestClassifier"):
            with self.subTest(name=name), self.assertRaisesRegex(GmlError, "不适用"):
                train(frame, task="quantile", algorithm=name)
