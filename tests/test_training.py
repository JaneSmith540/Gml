"""训练模型可以直接接表，也可接已经处理的切片。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class TrainingFlowTests(unittest.TestCase):
    def test_train_keeps_the_task_selected_at_the_split(self):
        nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "raw"},
                "params": {"target": "销量", "task": "regression"},
            },
            "prep": {
                "type": "table.Prepare@1",
                "inputs": {"data": "cut.first", "other": "cut.second"},
            },
            "fit": {"type": "table.Fit@1", "inputs": {"data": "prep"}},
        }
        with TemporaryDirectory() as folder:
            (Path(folder) / "样本.csv").write_text(
                "温度,销量\n" + "".join(f"{x},{x % 2}\n" for x in range(20)),
                encoding="utf-8",
            )
            model = run(
                {"schemaVersion": 1, "nodes": nodes},
                target="fit.fitted",
                directory=folder,
            )
        self.assertEqual(model.task, "regression")
        self.assertEqual(type(model.model).__name__, "LinearRegression")
        self.assertEqual(model.prepared.train.shape, (16, 1))
        self.assertEqual(model.prepared.valid.shape, (4, 1))

    def test_raw_table_without_preparation_and_model_parameter_location(self):
        nodes = {
            "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "fit": {
                "type": "table.Fit@1",
                "inputs": {"data": "raw"},
                "params": {"algorithm": "tree", "max_depth": 2},
            },
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        model = run(graph, target="fit")
        self.assertEqual(model.model.get_depth(), 2)
        self.assertEqual(model.prepared.train.shape, (150, 4))
        nodes["fit"]["params"]["kwargs"] = {"max_dept": 5}
        with self.assertRaises(NodeError) as caught:
            run(graph, target="fit")
        self.assertEqual(
            (caught.exception.node_id, caught.exception.field),
            ("fit", "kwargs.max_dept"),
        )
