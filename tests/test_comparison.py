"""对比结果保留不同任务的指标，核对每个模型评估的样本。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.evaluate.execute import Report
from package.runtime.comparison import compare_reports
from package.runtime.engine import WorkflowSession


def evaluate(data, **params):
    return {"type": "table.Evaluate@1", "inputs": {"data": data}, "params": params}


class ComparisonTests(unittest.TestCase):
    def test_separate_tasks_and_missing_r2(self):
        graph = {
            "nodes": {
                "data": {"type": "dataset.File@1"},
                "a": evaluate("data", actual="价格", predicted="估价"),
                "b": evaluate("data", actual="种类", predicted="预测类别"),
            }
        }
        results = {
            "data": pl.DataFrame({"价格": [10], "种类": ["不应出现在对比中的标签"]}),
            "a": Report(
                "regression", {"mae": 1.0, "rmse": 1.0, "r2": None}, pl.DataFrame()
            ),
        }
        self.assertIsNone(compare_reports(graph, results))
        results["b"] = Report("classification", {"accuracy": 1.0}, pl.DataFrame())
        groups = compare_reports(graph, results)
        self.assertEqual([g["task"] for g in groups], ["regression", "classification"])
        self.assertEqual([g["taskLabel"] for g in groups], ["回归", "分类"])
        self.assertFalse(any(g["comparable"] for g in groups))
        self.assertEqual(
            [m["minimize"] for m in groups[0]["metrics"]], [True, True, False]
        )
        self.assertEqual(
            groups[1]["metrics"],
            [{"key": "accuracy", "label": "准确率", "minimize": False}],
        )
        self.assertEqual(groups[0]["metrics"][1]["label"], "均方根误差 RMSE")
        row = groups[0]["rows"][0]
        self.assertIsNone(row["metrics"]["r2"])
        self.assertIsNone(row["model"])
        self.assertEqual((row["target"], row["predicted"]), ("价格", "估价"))
        self.assertNotIn(
            "不应出现在对比中的标签",
            json.dumps(groups, ensure_ascii=False, allow_nan=False),
        )

    def test_same_values_from_different_tables_are_not_enough(self):
        table = pl.DataFrame({"实际值": [0, 1], "甲": [0, 1], "乙": [1, 1]})
        graph = {
            "nodes": {
                "first": {"type": "dataset.File@1"},
                "second": {"type": "dataset.File@1"},
                "a": evaluate("first", predicted="甲"),
                "b": evaluate("second", predicted="乙"),
            }
        }
        values = {
            "first": table,
            "second": table.clone(),
            "a": Report("classification", {"accuracy": 1.0}, pl.DataFrame()),
            "b": Report("classification", {"accuracy": 0.5}, pl.DataFrame()),
        }
        self.assertFalse(compare_reports(graph, values)[0]["comparable"])
        graph["nodes"]["b"]["inputs"]["data"] = "first"
        self.assertTrue(compare_reports(graph, values)[0]["comparable"])


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class ModelTests(unittest.TestCase):
    def test_direct_validation_inputs_must_match(self):
        with TemporaryDirectory() as folder:
            nodes = {}
            for key, x, y in (
                ("train", [1, 2, 3], [1, 2, 3]),
                ("first", [4, 5], [4, 5]),
                ("second", [44, 55], [4, 5]),
            ):
                name = f"{key}.csv"
                pl.DataFrame({"x": x, "y": y}).write_csv(Path(folder) / name)
                nodes[key] = {"type": "dataset.File@1", "params": {"file": name}}
            for model, other in (("a", "first"), ("b", "second")):
                nodes[model] = {
                    "type": "table.Fit@1",
                    "inputs": {"data": "train", "other": other},
                    "params": {"task": "regression", "target": "y"},
                }
                nodes[f"{model}_score"] = evaluate(f"{model}.predictions")
            graph = {"schemaVersion": 1, "nodes": nodes}
            session = WorkflowSession(directory=Path(folder))
            values = session.run_all(graph)
            # 两份验证表的原行号和实际值都相同，特征却不同。
            self.assertFalse(compare_reports(graph, values)[0]["comparable"])
            nodes["b"]["inputs"]["other"] = "first"
            values = session.run_all(graph)
            self.assertTrue(compare_reports(graph, values)[0]["comparable"])

    def test_prediction_ports_and_fold_assignments(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {
                    "type": "dataset.Sklearn@1",
                    "params": {"dataset": "load_iris"},
                },
                "a": {"type": "table.Fit@1", "inputs": {"data": "source"}},
                "b": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "source"},
                    "params": {"algorithm": "tree"},
                },
                "spare": {"type": "table.Fit@1", "inputs": {"data": "source"}},
                "pred": {"type": "table.Predict@1", "inputs": {"data": "b.fitted"}},
                "report": evaluate("a.predictions"),
                "other": evaluate("pred"),
            },
        }
        session = WorkflowSession()
        values = session.run_all(graph)
        group = compare_reports(graph, values)[0]
        self.assertTrue(group["comparable"])
        self.assertNotIn("predictions", vars(values["spare"]))
        rows = {row["report"]: row for row in group["rows"]}
        self.assertEqual(rows["report"]["estimator"], "LogisticRegression")
        self.assertEqual(rows["other"]["model"], "b")
        self.assertEqual(rows["other"]["count"], 150)
        self.assertEqual(rows["other"]["folds"], 5)
        self.assertEqual(rows["other"]["metrics"], values["other"].metrics)

        graph["nodes"]["b"]["params"]["seed"] = 11
        changed = compare_reports(graph, session.run_all(graph))[0]
        self.assertFalse(changed["comparable"])
