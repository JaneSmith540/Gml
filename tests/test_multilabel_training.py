"""从多列目标的选择到表格、模型和折外结果的复用。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.runtime.column_hints import infer_columns
from package.runtime.engine import WorkflowSession
from package.runtime.objects import ObjectStore
from package.runtime.preview import preview_result, result_table
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError
from package.shared.preprocessing import prepare
from package.shared.rows import changed_columns, head

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/multilabel-classification.gml.json"
)


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class MultilabelWorkflowTests(unittest.TestCase):
    def test_multiple_targets_are_excluded_before_encoding_and_refit(self):
        data = pl.DataFrame(
            {"店": ["甲", "乙"], "店=甲": [0, 1], "运动": [True, False]}
        )
        labels = ["店=甲", "运动"]
        first = prepare(data, target=labels)
        self.assertCountEqual(first.train.columns, ["店=甲 (2)", "店=乙"])
        second = prepare(first)
        self.assertEqual(second.target, labels)
        labels.reverse()
        refit = second.refit(data)
        self.assertEqual(refit.target, ["店=甲", "运动"])
        self.assertTrue(refit.transform(data[["店"]]).equals(second.train))
        with self.assertRaisesRegex(GmlError, "第一块"):
            prepare(first, target=labels)
        for invalid in ([], ["店"], ["运动", "运动"], ["店", 1], ["店", "不存在"]):
            with self.subTest(target=invalid), self.assertRaises(GmlError) as caught:
                prepare(data, target=invalid)
            self.assertEqual(caught.exception.field, "target")

    def test_example_roundtrip_and_saved_model_predict_without_answers(self):
        graph = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        graph.pop("layout")
        self.assertEqual(parse_python(generate_python(graph)), graph)
        session = WorkflowSession()
        report = session.run(graph, target="report")
        table = session.run(graph, target="fit.predictions")
        self.assertEqual(report.labels, ("图书", "运动", "数码"))
        self.assertEqual(table.shape, (40, 10))
        self.assertEqual(
            session.cached_columns(graph, "fit.predictions")["labels"],
            list(report.labels),
        )
        result = session.run(graph, target="fit")
        self.assertEqual(result.prepared.train.shape, (160, 6))
        self.assertIn(
            {"label": "目标列", "value": "图书、运动、数码"},
            preview_result(result)["stats"],
        )
        new = result.prepared.other.drop(*report.labels)
        with TemporaryDirectory() as folder:
            saved = load_model(save_model(result.fitted, directory=folder))
            predicted = infer_table(new, saved)
            self.assertEqual(predicted.labels, report.labels)
            self.assertTrue(
                predicted.drop("原行号").equals(table[predicted.columns[1:]])
            )

    def test_csv_fold_predictions_keep_original_rows_and_cached_label_order(self):
        from tests.test_cross_validation import workflow

        graph = workflow(
            {"type": "dataset.File@1", "params": {"file": "兴趣.csv"}},
            method="kfold",
            folds=3,
        )
        nodes = graph["nodes"]
        labels = ["运动", "图书"]
        nodes["prep"]["params"] = {"target": labels}
        nodes["fit"]["params"] = {"task": "multilabel", "algorithm": "tree"}
        nodes["predict"]["inputs"]["data"] = "fit.predictions"
        with TemporaryDirectory() as folder:
            (Path(folder) / "兴趣.csv").write_text(
                "次数,图书,运动\n"
                + "".join(f"{i},{i % 2},{i // 2 % 2}\n" for i in range(24)),
                encoding="utf-8",
            )
            self.assertEqual(infer_columns(graph, "prep", folder)["target"], labels)
            session = WorkflowSession(directory=folder)
            report = session.run(graph, target="report")
            table = session.last_values["predict"]
            self.assertEqual(report.folds.height, 3)
            self.assertEqual(table["原行号"].to_list(), list(range(1, 25)))
            self.assertEqual(
                table["实际_运动"].to_list(), [i // 2 % 2 for i in range(24)]
            )
            part = result_table(table, table="table", fold=2)
            self.assertEqual(part.height, 8)
            self.assertEqual(part.labels, tuple(labels))
            subset = changed_columns(table, table.drop("概率_运动", "概率_图书"))
            self.assertEqual(head(subset.clone(), 2).labels, tuple(labels))
            self.assertEqual(evaluate_table(subset).metrics, report.metrics)
            store = ObjectStore(Path(folder) / "objects")
            store.record(graph, session.last_values)
            entry = next(
                item for item in store.list() if item["output"] == "fit.predictions"
            )
            mirror = store.read("data", entry["id"])
            self.assertEqual(evaluate_table(mirror).metrics, report.metrics)
            labels.reverse()
            updated = session.run(graph, target="report")
            self.assertEqual(updated.labels, tuple(labels))
            self.assertEqual(report.labels, ("运动", "图书"))
            self.assertEqual(set(session.reused), {"raw", "cut"})
            self.assertIn("fit", session.executed)
