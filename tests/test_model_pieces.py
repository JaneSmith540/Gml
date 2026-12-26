"""同一个算法可连接多份配置，在 JSON、Python 和连续运行中保持各分支独立。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import WorkflowSession, run
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import NodeError


def _graph():
    nodes = {
        "data": {"type": "dataset.File@1", "params": {"file": "销量.csv"}},
        "choose": {"type": "model.Define@1", "params": {"algorithm": "forest"}},
    }
    for key, depth in (("a", 1), ("b", 4)):
        nodes[key] = {
            "type": "model.Configure@1",
            "inputs": {"definition": "choose"},
            "params": {"max_depth": depth, "seed": 17, "kwargs": {"n_estimators": 3}},
        }
        nodes["fit_" + key] = {
            "type": "table.Fit@1",
            "inputs": {"data": "data", "definition": key},
            "params": {
                "task": "regression",
                "target": "销量",
                "oof_folds": 2,
                "algorithm": "Ridge",
                "kwargs": {"alpha": 0.5},
            },
        }
    return {"schemaVersion": 1, "nodes": nodes}


class PieceGraphTests(unittest.TestCase):
    def test_round_trip_retains_local_options_and_shared_definition(self):
        graph = _graph()
        code = generate_python(graph)
        self.assertIn("ml.define_model(", code)
        self.assertIn("ml.configure_model(definition=choose", code)
        self.assertIn("definition=a", code)
        self.assertEqual(parse_python(code), graph)

    def test_untrained_definition_cannot_predict_or_replace_data(self):
        graph = _graph()
        nodes = graph["nodes"]
        nodes["fit_a"]["inputs"]["data"] = "choose"
        with self.assertRaises(NodeError) as caught:
            run(graph, target="fit_a")
        self.assertEqual(caught.exception.port, "data")
        nodes["infer"] = {
            "type": "table.Infer@1",
            "inputs": {"model": "a", "data": "data"},
        }
        with self.assertRaises(NodeError) as caught:
            run(graph, target="infer")
        self.assertEqual(caught.exception.port, "model")


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class ModelBranchTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        (Path(folder) / "销量.csv").write_text(
            "温度,销量\n" + "".join(f"{i},{i * i}\n" for i in range(20)),
            encoding="utf-8",
        )
        self.session = WorkflowSession(directory=folder)
        self.graph = _graph()
        self.nodes = self.graph["nodes"]

    def test_changing_one_configuration_leaves_the_other_fitted_model_untouched(self):
        initial = self.session.run_all(self.graph)
        for key, depth in (("fit_a", 1), ("fit_b", 4)):
            result = initial[key]
            self.assertEqual(result.model_id, "RandomForestRegressor")
            self.assertEqual(result.model.max_depth, depth)
            self.assertEqual(result.model.n_estimators, 3)
            self.assertEqual(result.model.random_state, 17)
            self.assertEqual(result.predictions["折号"].n_unique(), 2)
        self.nodes["a"]["params"]["max_depth"] = 2
        updated = self.session.run_all(self.graph)
        self.assertEqual(set(self.session.executed), {"a", "fit_a"})
        self.assertIs(updated["fit_b"], initial["fit_b"])
        self.assertEqual(updated["fit_a"].model.max_depth, 2)
        self.nodes["choose"]["params"]["algorithm"] = "ExtraTreesRegressor"
        changed = self.session.run_all(self.graph)
        for key in ("fit_a", "fit_b"):
            self.assertEqual(changed[key].model_id, "ExtraTreesRegressor")

    def test_direct_selection_uses_defaults_and_disconnect_restores_local_settings(
        self,
    ):
        fit = self.nodes["fit_a"]
        fit["inputs"]["definition"] = "choose"
        fit["params"].update(max_depth=8, seed=7)
        result = self.session.run(self.graph, target="fit_a")
        self.assertEqual((result.model.max_depth, result.seed), (6, 42))
        del fit["inputs"]["definition"]
        local = self.session.run(self.graph, target="fit_a")
        self.assertEqual(local.model_id, "Ridge")
        self.assertEqual((local.model.alpha, local.seed), (0.5, 7))

    def test_invalid_option_points_to_configuration(self):
        self.nodes["a"]["params"]["kwargs"] = {"typo": 3}
        with self.assertRaises(NodeError) as caught:
            self.session.run(self.graph, target="fit_a")
        self.assertEqual(
            (caught.exception.node_id, caught.exception.field), ("a", "kwargs.typo")
        )
