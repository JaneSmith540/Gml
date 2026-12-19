"""从本地数据和内置数据选列，检查下游得到的列名和行号。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


def select(source, pairs):
    return {
        "type": "table.SelectColumns@1",
        "inputs": {"data": source},
        "params": {"columns": {"pairs": pairs}},
    }


class SelectWorkflowTests(unittest.TestCase):
    def test_correct_missing_column_and_preview(self):
        nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "分数.csv"}},
            "pick": select("raw", [["成绩", "score"]]),
            "sample": {"type": "table.FirstRows@1", "inputs": {"data": "pick"}},
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        with TemporaryDirectory() as folder:
            Path(folder, "分数.csv").write_text(
                "编号,分数\n1,87\n2,92\n", encoding="utf-8"
            )
            with self.assertRaises(NodeError) as caught:
                run(graph, target="sample", directory=folder)
            error = caught.exception
            self.assertEqual((error.node_id, error.field), ("pick", "columns"))
            self.assertEqual(error.details, {"missing": ["成绩"]})
            nodes["pick"] = select("raw", [["分数", "score"]])
            result = run(graph, target="sample", directory=folder)
        self.assertEqual(result.columns, ["score"])
        self.assertEqual(result.rows(), [(87,), (92,)])

    @unittest.skipUnless(find_spec("sklearn"), "未安装 sklearn 可选依赖")
    def test_train_after_renaming_target_and_filtering_features(self):
        nodes = {
            "iris": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "iris"},
                "params": {"target": "target"},
            },
            "pick": select(
                "cut.first", [["sepal width (cm)", "花萼宽"], ["target", "类别"]]
            ),
            "fit": {
                "type": "table.Fit@1",
                "inputs": {"data": "pick"},
                "params": {"algorithm": "tree"},
            },
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        model = run(graph, target="fit.fitted")
        self.assertEqual(model.prepared.target, "类别")
        self.assertEqual(model.prepared.train.columns, ["花萼宽"])
        self.assertEqual(
            model.predictions["原行号"].to_list(), sorted(model.prepared.data.row_ids)
        )
