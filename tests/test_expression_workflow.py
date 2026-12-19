"""表达式接入文件和内置数据集，结果可以继续计算或训练。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


def formula(source, text):
    return {
        "type": "table.Expression@1",
        "inputs": {"data": source},
        "params": {"expression": text},
    }


class ExpressionWorkflowTests(unittest.TestCase):
    def test_calculate_from_file_and_point_to_missing_column(self):
        nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "明细.csv"}},
            "cost": formula("raw", 'df["金额"] = df["单价"] * df["数量"]'),
            "total": formula("cost", 'df["金额"].sum()'),
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        with TemporaryDirectory() as root:
            (Path(root) / "明细.csv").write_text(
                "单价,数量\n3,4\n5,6\n", encoding="utf-8"
            )
            self.assertEqual(run(graph, target="total", directory=root).item(), 42)
            nodes["cost"] = formula("raw", 'df["金额"] = df["价格"] * df["数量"]')
            with self.assertRaises(NodeError) as caught:
                run(graph, target="total", directory=root)
            error = caught.exception
            self.assertEqual((error.node_id, error.field), ("cost", "expression"))
            self.assertEqual(error.details["missing"], ["价格"])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_iris_feature_used_in_all_folds(self):
        nodes = {
            "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "extra": formula("raw", 'df["加五"] = df["sepal width (cm)"] + 5'),
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "extra"},
                "params": {"target": "target", "method": "kfold", "folds": 3},
            },
            "prep": {
                "type": "table.Prepare@1",
                "inputs": {"data": "cut.first", "other": "cut.second"},
            },
            "fit": {
                "type": "table.Fit@1",
                "inputs": {"data": "prep"},
                "params": {"algorithm": "tree"},
            },
        }
        model = run({"schemaVersion": 1, "nodes": nodes}, target="fit")
        self.assertEqual(model.model.n_features_in_, 5)
        self.assertEqual(model.predictions["折号"].n_unique(), 3)
        self.assertEqual(model.predictions["原行号"].to_list(), list(range(1, 151)))
