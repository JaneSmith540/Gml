"""核对特征重要性接线、Python 往返和只重算下游分支。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import WorkflowSession
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import NodeError


class ImportanceWorkflowTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "样本.csv").write_text(
            "数量,常量,金额\n" + "".join(f"{i},1,{2 * i}\n" for i in range(30)),
            encoding="utf-8",
        )
        self.session = WorkflowSession(directory=root)
        self.nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "raw"},
                "params": {"target": "金额", "task": "regression"},
            },
            "fit": {"type": "table.Fit@1", "inputs": {"data": "cut.first"}},
            "rank": {
                "type": "table.FeatureImportance@1",
                "inputs": {"model": "fit.fitted", "data": "cut.second"},
                "params": {"method": "permutation", "repeats": 2, "seed": 7},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def test_python_roundtrip_and_contract(self):
        code = generate_python(self.graph)
        self.assertIn("ml.feature_importance(", code)
        self.assertEqual(parse_python(code), self.graph)
        self.nodes["rank"]["inputs"]["model"] = "fit.predictions"
        with self.assertRaises(NodeError) as caught:
            generate_python(self.graph)
        self.assertEqual(caught.exception.port, "model")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_reuses_training_and_exports_ranked_scores(self):
        run = self.session.run
        table = run(self.graph, target="rank")
        self.assertEqual(table["特征名"].to_list(), ["数量", "常量"])
        self.assertGreater(table["特征重要性"][0], 0)
        self.assertEqual(table["特征重要性"][1], 0)
        self.assertIn("RMSE", table["评价指标"][0])
        self.nodes["rank"]["params"]["repeats"] = 3
        self.assertEqual(run(self.graph, target="rank")["重复次数"][0], 3)
        self.assertEqual(self.session.executed, ["rank"])
        self.assertNotIn("predictions", vars(self.session.last_values["fit"]))
        del self.nodes["rank"]["inputs"]["data"]
        with self.assertRaises(NodeError) as caught:
            run(self.graph, target="rank")
        self.assertEqual(caught.exception.port, "data")
        self.nodes["rank"]["params"] = {"method": "native"}
        self.nodes["rank"]["inputs"]["data"] = "fit.predictions"
        native = run(self.graph, target="rank")
        self.assertNotIn("fit.predictions", self.session.executed)
        self.assertEqual(parse_python(generate_python(self.graph)), self.graph)
        self.assertEqual(native["计算方法"][0], "系数绝对值")
        self.assertEqual(native["特征重要性"][0], abs(native["系数"][0]))
        self.nodes["fit"]["params"] = {"algorithm": "tree"}
        tree = run(self.graph, target="rank")
        self.assertEqual(tree["计算方法"][0], "不纯度下降占比")
        self.assertAlmostEqual(tree["特征重要性"].sum(), 1)
