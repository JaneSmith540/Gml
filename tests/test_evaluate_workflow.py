"""从本地表格或 sklearn 数据集运行到评估。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.nodes.evaluate.preview import preview
from package.runtime.engine import run
from package.shared._error import NodeError


class EvaluationFlowTests(unittest.TestCase):
    def setUp(self):
        self.nodes = {
            "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "raw"},
                "params": {"target": "target"},
            },
            "prep": {
                "type": "table.Prepare@1",
                "inputs": {"data": "cut.first", "other": "cut.second"},
            },
            "fit": {"type": "table.Fit@1", "inputs": {"data": "prep"}},
            "predict": {"type": "table.Predict@1", "inputs": {"data": "fit"}},
            "report": {"type": "table.Evaluate@1", "inputs": {"data": "predict"}},
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_holdout_and_direct_prediction_port_are_equivalent(self):
        from sklearn.metrics import accuracy_score, f1_score

        scores = run(self.graph, target="predict")
        result = run(self.graph, target="report")
        y, p = scores["实际值"].to_numpy(), scores["预测值"].to_numpy()
        self.assertEqual(len(p), 30)
        self.assertAlmostEqual(result.metrics["accuracy"], accuracy_score(y, p))
        self.assertAlmostEqual(
            result.metrics["f1_macro"], f1_score(y, p, average="macro")
        )
        self.nodes["report"]["inputs"]["data"] = "fit.predictions"
        self.assertEqual(result.metrics, run(self.graph, target="report").metrics)
        json.dumps(preview(result), allow_nan=False)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_integer_regression_is_not_scored_as_classification(self):
        self.nodes["raw"] = {"type": "dataset.File@1", "params": {"file": "样本.csv"}}
        self.nodes["cut"]["params"] = {"task": "regression", "target": "数量"}
        with TemporaryDirectory() as folder:
            (Path(folder) / "样本.csv").write_text(
                "x,数量\n" + "1,0\n2,1\n" * 10, encoding="utf-8"
            )
            report = run(self.graph, target="report", directory=folder)
        self.assertEqual(report.task, "regression")
        self.assertAlmostEqual(report.metrics["mae"], 0.0)

    def test_missing_actual_column_identifies_the_report(self):
        self.nodes["raw"] = {"type": "dataset.File@1", "params": {"file": "样本.csv"}}
        self.nodes["report"]["inputs"]["data"] = "raw"
        with TemporaryDirectory() as folder:
            (Path(folder) / "样本.csv").write_text("预测值\n10\n", encoding="utf-8")
            with self.assertRaises(NodeError) as caught:
                run(self.graph, target="report", directory=folder)
        self.assertEqual(
            (caught.exception.node_id, caught.exception.field), ("report", "actual")
        )
