"""训练模型可以直接接表，也可接已经处理的切片。"""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.runtime.engine import run
from package.shared._error import NodeError


def _training_graph(dataset, **params):
    nodes = {
        "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": dataset}},
        "fit": {"type": "table.Fit@1", "inputs": {"data": "raw"}, "params": params},
    }
    return {"schemaVersion": 1, "nodes": nodes}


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
                target="fit",
                directory=folder,
            )
        self.assertEqual(model.task, "regression")
        self.assertEqual(type(model.model).__name__, "LinearRegression")
        self.assertEqual(model.prepared.train.shape, (16, 1))
        self.assertEqual(model.prepared.valid.shape, (4, 1))

    def test_raw_table_without_preparation_and_model_parameter_location(self):
        graph = _training_graph("load_iris", algorithm="tree", max_depth=2)
        model = run(graph, target="fit")
        self.assertEqual(model.model.get_depth(), 2)
        self.assertEqual(model.prepared.train.shape, (150, 4))
        graph["nodes"]["fit"]["params"]["kwargs"] = {"max_dept": 5}
        with self.assertRaises(NodeError) as caught:
            run(graph, target="fit")
        self.assertEqual(
            (caught.exception.node_id, caught.exception.field),
            ("fit", "kwargs.max_dept"),
        )

    def test_classifier_without_probabilities_keeps_out_of_fold_predictions(self):
        graph = _training_graph("load_iris", algorithm="LinearSVC", oof_folds=3)
        rows = run(graph, target="fit.predictions")
        self.assertEqual(rows.columns, ["原行号", "实际值", "预测值", "折号"])
        self.assertEqual(rows["原行号"].to_list(), list(range(1, 151)))
        self.assertEqual(rows["折号"].n_unique(), 3)
        self.assertEqual(rows["预测值"].null_count(), 0)

    def test_regressor_by_class_name_accepts_model_parameters(self):
        graph = _training_graph("load_diabetes", algorithm="Ridge", kwargs={"alpha": 2})
        result = run(graph, target="fit")
        self.assertEqual(result.task, "regression")
        self.assertEqual(type(result.model).__name__, "Ridge")
        self.assertEqual(result.model.alpha, 2)

    def test_classifier_probability_columns_follow_model_options(self):
        for enabled in (False, True):
            graph = _training_graph(
                "load_iris",
                algorithm="SVC",
                kwargs={"probability": enabled},
                oof_folds=2,
            )
            rows = run(graph, target="fit.predictions")
            columns = [c for c in rows.columns if c.startswith("概率_")]
            self.assertEqual(len(columns), 3 if enabled else 0)

    def test_binary_only_registration_rejects_multiclass_data(self):
        import polars as pl

        from package.shared._error import GmlError
        from package.shared.ml.registry import models_for
        from package.shared.training import train

        name = "DecisionTreeClassifier"
        spec = replace(models_for(("tabular",))[name], tasks=("binary",))
        graph = _training_graph("load_iris", algorithm=name)
        with patch("package.shared.training.models_for", return_value={name: spec}):
            with self.assertRaisesRegex(NodeError, "多分类") as caught:
                run(graph, target="fit")
            data = pl.DataFrame({"x": [1, 2, 3], "y": [0, 1, 2]})
            two = train(data.head(2), target="y", task="classification", algorithm=name)
            with self.assertRaisesRegex(GmlError, "多分类"):
                two.refit(data, data.head(1))
        self.assertEqual(caught.exception.field, "algorithm")

    def test_unknown_or_incompatible_algorithm_points_to_train_node(self):
        for name in ("MissingClassifier", "Ridge"):
            graph = _training_graph("load_iris", algorithm=name, task="classification")
            with self.subTest(algorithm=name):
                with self.assertRaises(NodeError) as caught:
                    run(graph, target="fit")
                self.assertEqual(caught.exception.node_id, "fit")
                self.assertEqual(caught.exception.field, "algorithm")
