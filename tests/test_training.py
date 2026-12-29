"""训练模型可以直接接表，也可接已经处理的切片。"""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.nodes.train.preview import summary
from package.runtime.artifacts import load_model, save_model
from package.runtime.engine import WorkflowSession, run
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import NodeError


def _training_graph(dataset, **params):
    nodes = {
        "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": dataset}},
        "fit": {"type": "table.Fit@1", "inputs": {"data": "raw"}, "params": params},
    }
    return {"schemaVersion": 1, "nodes": nodes}


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class TrainingFlowTests(unittest.TestCase):
    def test_task_and_modalities_round_trip_independently(self):
        graph = _training_graph("load_iris", task="multiclass", modalities=["tabular"])
        restored = parse_python(generate_python(graph))
        self.assertEqual(graph, restored)
        self.assertEqual(run(restored, target="fit").model_id, "LogisticRegression")

    def test_binary_keeps_classification_predictions_and_model_archive(self):
        graph = _training_graph(
            "load_breast_cancer", task="binary", algorithm="tree", oof_folds=3
        )
        restored = parse_python(generate_python(json.loads(json.dumps(graph))))
        self.assertEqual(restored, graph)
        result = run(restored, target="fit")
        self.assertIn("二分类", summary(result))
        self.assertEqual(result.model_id, "DecisionTreeClassifier")
        self.assertEqual(result.predictions.task, "classification")
        self.assertEqual(result.predictions["折号"].n_unique(), 3)
        with TemporaryDirectory() as folder:
            saved = save_model(result.fitted, directory=folder)
            self.assertEqual(load_model(saved).task, "classification")

    def test_linked_multiclass_keeps_rolling_folds_and_scores(self):
        from tests.test_cross_validation import workflow

        graph = workflow(
            {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
            method="time_rolling_window",
            folds=3,
            fold=2,
            target="类别",
            task="regression",
        )
        nodes = graph["nodes"]
        nodes["tree"] = {"type": "model.Define@1", "params": {"algorithm": "tree"}}
        nodes["fit"]["inputs"]["definition"] = "tree"
        nodes["fit"]["params"]["task"] = "multiclass"
        nodes["predict"]["inputs"]["data"] = "fit.predictions"
        restored = parse_python(generate_python(graph))
        self.assertEqual(restored, graph)
        with TemporaryDirectory() as folder:
            # 首折只有两类，当前查看的第二折才出现第三类。
            labels = [0, 1, 0, 1, 0, 2, 1, 0, 1, 0, 1]
            (Path(folder) / "样本.csv").write_text(
                "时刻,类别\n" + "".join(f"{i},{v}\n" for i, v in enumerate(labels)),
                encoding="utf-8",
            )
            session = WorkflowSession(directory=folder)
            model = session.run(restored, target="fit")
            self.assertIn("多分类", summary(model))
            self.assertEqual(model.model_id, "DecisionTreeClassifier")
            self.assertEqual(model.predictions["原行号"].to_list(), list(range(6, 12)))
            self.assertEqual(model.predictions["折号"].to_list(), [1, 1, 2, 2, 3, 3])
            report = session.run(restored, target="report")
            self.assertEqual(report.task, "classification")
            self.assertIn("accuracy", report.metrics)
            self.assertEqual(report.folds.height, 3)

    def test_invalid_task_or_class_count_points_to_task(self):
        for dataset, task, message in (
            ("load_iris", "binary", "二分类.*当前有 3 个"),
            ("load_breast_cancer", "multiclass", "多分类.*当前有 2 个"),
            ("load_iris", "detection", "暂不支持目标检测"),
            ("load_iris", "unknown", "无法识别"),
        ):
            with (
                self.subTest(task=task),
                self.assertRaisesRegex(NodeError, message) as caught,
            ):
                run(_training_graph(dataset, task=task), target="fit")
            self.assertEqual(
                (caught.exception.node_id, caught.exception.field), ("fit", "task")
            )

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
            for task in ("auto", "multiclass"):
                graph["nodes"]["fit"]["params"]["task"] = task
                with self.assertRaisesRegex(NodeError, "多分类") as caught:
                    run(graph, target="fit")
                self.assertEqual(caught.exception.field, "algorithm")
            data = pl.DataFrame({"x": [1, 2, 3], "y": [0, 1, 2]})
            two = train(data.head(2), target="y", task="classification", algorithm=name)
            with self.assertRaisesRegex(GmlError, "多分类"):
                two.refit(data, data.head(1))

    def test_unknown_or_incompatible_algorithm_points_to_train_node(self):
        for name in ("MissingClassifier", "Ridge"):
            graph = _training_graph("load_iris", algorithm=name, task="classification")
            with self.subTest(algorithm=name):
                with self.assertRaises(NodeError) as caught:
                    run(graph, target="fit")
                self.assertEqual(caught.exception.node_id, "fit")
                self.assertEqual(caught.exception.field, "algorithm")
