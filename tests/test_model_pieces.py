"""模型定义同时保存算法和参数。多个训练分支共用定义，各自拟合模型。"""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.runtime.engine import WorkflowSession, run
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import NodeError


def _graph():
    nodes = {
        "data": {"type": "dataset.File@1", "params": {"file": "销量.csv"}},
        "forest": {
            "type": "model.Define@1",
            "params": {
                "algorithm": "forest",
                "max_depth": 4,
                "seed": 17,
                "kwargs": {"n_estimators": 3},
            },
        },
    }
    for key in ("fit_a", "fit_b"):
        nodes[key] = {
            "type": "table.Fit@1",
            "inputs": {"data": "data", "definition": "forest"},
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
        self.assertEqual(code.count("ml.define_model("), 1)
        self.assertEqual(code.count("definition=forest"), 2)
        self.assertEqual(parse_python(code), graph)

    def test_definition_ports_reject_wrong_states_before_reading_data(self):
        for source, target, port in (
            ("forest", "fit_a", "data"),
            ("forest", "infer", "model"),
            ("data", "fit_a", "definition"),
            ("fit_a.fitted", "fit_b", "definition"),
        ):
            with self.subTest(source=source, target=target):
                graph = _graph()
                nodes = graph["nodes"]
                nodes["infer"] = {
                    "type": "table.Infer@1",
                    "inputs": {"model": "fit_a.fitted", "data": "data"},
                }
                nodes[target]["inputs"][port] = source
                with self.assertRaises(NodeError) as caught:
                    run(graph, target=target)
                error = caught.exception
                self.assertEqual(error.code, "INCOMPATIBLE_PORT")
                self.assertEqual((error.node_id, error.port), (target, port))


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

    def test_iris_split_matches_local_forest_and_refits_independent_models(self):
        from tests.test_cross_validation import workflow

        graph = workflow(
            {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            method="kfold",
            folds=3,
            fold=2,
            seed=42,
            target="target",
        )
        nodes = graph["nodes"]
        nodes["forest"] = self.nodes["forest"]
        nodes["fit"]["params"] = nodes["forest"]["params"].copy()
        nodes["linked"] = {
            "type": "table.Fit@1",
            "inputs": {"data": "prep", "definition": "forest"},
        }
        local = self.session.run(graph, target="fit")
        linked = self.session.run(graph, target="linked")
        self.assertEqual(linked.model_id, "RandomForestClassifier")
        models = [linked.model]
        refit = linked.refit

        def record_refit(data, other):
            result = refit(data, other)
            models.append(result.model)
            return result

        # 复用当前查看的第 2 折，其他两折必须各自得到一个新模型。
        with patch.object(linked, "refit", record_refit):
            self.assertTrue(linked.predictions.equals(local.predictions))
        self.assertEqual(len({id(model) for model in models}), 3)
        for model in models:
            self.assertEqual(model.get_params(), local.model.get_params())

    def test_csv_regression_matches_local_forest_after_python_round_trip(self):
        fit = self.nodes["fit_a"]
        self.nodes["local"] = {
            "type": "table.Fit@1",
            "inputs": {"data": "data"},
            "params": {**fit["params"], **self.nodes["forest"]["params"]},
        }
        restored = parse_python(generate_python(self.graph))
        results = self.session.run_all(restored)
        linked = results["fit_a"]
        self.assertTrue(results["local"].predictions.equals(linked.predictions))
        self.assertEqual(linked.predictions["折号"].n_unique(), 2)
        self.assertEqual(linked.model_id, "RandomForestRegressor")
        self.assertEqual(linked.model.n_estimators, 3)
        self.assertEqual(linked.model.random_state, 17)

    def test_shared_definition_fits_independent_models_and_updates_both(self):
        first = self.session.run_all(self.graph)
        a, b = first["fit_a"].model, first["fit_b"].model
        self.assertIsNot(a, b)
        self.assertIsNot(a.estimators_[0], b.estimators_[0])
        self.assertEqual(a.get_params(), b.get_params())
        self.nodes["forest"]["params"]["algorithm"] = "ExtraTreesRegressor"
        changed = self.session.run_all(self.graph)
        for key in ("fit_a", "fit_b"):
            self.assertEqual(changed[key].model_id, "ExtraTreesRegressor")

    def test_editing_a_copy_only_retrains_its_branch(self):
        self.nodes["copy"] = deepcopy(self.nodes["forest"])
        self.nodes["fit_b"]["inputs"]["definition"] = "copy"
        initial = self.session.run_all(self.graph)
        self.nodes["copy"]["params"]["max_depth"] = 2
        updated = self.session.run_all(self.graph)
        self.assertEqual(set(self.session.executed), {"copy", "fit_b"})
        self.assertIs(updated["fit_a"], initial["fit_a"])
        self.assertEqual(updated["fit_a"].model.max_depth, 4)
        self.assertEqual(updated["fit_b"].model.max_depth, 2)

    def test_linked_definition_ignores_local_options_until_disconnect(self):
        fit = self.nodes["fit_a"]
        self.nodes["forest"]["params"] = {"algorithm": "forest"}
        result = self.session.run(self.graph, target="fit_a")
        self.assertEqual((result.model.max_depth, result.seed), (6, 42))
        fit["params"].update(max_depth=8, seed=-1)
        self.assertEqual(parse_python(generate_python(self.graph)), self.graph)
        self.assertIs(self.session.run(self.graph, target="fit_a"), result)
        self.assertEqual(self.session.executed, [])
        del fit["inputs"]["definition"]
        with self.assertRaises(NodeError) as caught:
            self.session.run(self.graph, target="fit_a")
        self.assertEqual(caught.exception.field, "seed")
        fit["params"]["seed"] = 7
        local = self.session.run(self.graph, target="fit_a")
        self.assertEqual(local.model_id, "Ridge")
        self.assertEqual((local.model.alpha, local.seed), (0.5, 7))

    def test_incompatible_algorithm_points_to_the_connected_input(self):
        self.nodes["forest"]["params"]["algorithm"] = "RandomForestClassifier"
        with self.assertRaises(NodeError) as caught:
            self.session.run(self.graph, target="fit_a")
        error = caught.exception
        self.assertEqual(error.code, "ALGORITHM_TASK_MISMATCH")
        self.assertEqual((error.node_id, error.port), ("fit_a", "definition"))
        self.assertIsNone(error.field)

    def test_invalid_option_points_to_definition(self):
        self.nodes["forest"]["params"]["kwargs"] = {"typo": 3}
        with self.assertRaises(NodeError) as caught:
            self.session.run(self.graph, target="fit_a")
        self.assertEqual(
            (caught.exception.node_id, caught.exception.field),
            ("forest", "kwargs.typo"),
        )
