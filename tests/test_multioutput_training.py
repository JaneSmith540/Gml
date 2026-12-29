"""多目标回归的完整工作流、模型版本和分折结果。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_data, save_data
from package.runtime.engine import WorkflowSession
from package.runtime.objects import ObjectStore
from package.runtime.preview import result_table
from package.runtime.python_view import generate_python, parse_python
from package.shared.rows import changed_columns, head

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/multioutput-regression.gml.json"
)


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class MultioutputWorkflowTests(unittest.TestCase):
    def test_example_model_versions_and_independent_predictions(self):
        graph = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        graph.pop("layout")
        self.assertEqual(parse_python(generate_python(graph)), graph)
        session = WorkflowSession()
        report = session.run(graph, target="report")
        result = session.last_values["fit"]
        self.assertEqual(result.prepared.train.shape, (160, 4))
        table = result.predictions
        self.assertEqual(table.shape, (40, 5))
        info = session.cached_columns(graph, "fit.predictions")
        self.assertEqual(info["task"], "multioutput")
        self.assertEqual(info["labels"], ["供暖能耗", "制冷能耗"])
        self.assertEqual(report.labels, tuple(info["labels"]))
        with TemporaryDirectory() as folder:
            store = ObjectStore(Path(folder) / "objects")
            store.record(graph, session.last_values)
            graph["nodes"]["define"]["params"]["kwargs"]["alpha"] = 100.0
            updated = session.run(graph, target="report")
            self.assertNotEqual(report.metrics, updated.metrics)
            self.assertEqual(
                set(session.executed), {"define", "fit", "fit.predictions", "report"}
            )
            store.record(graph, session.last_values)
            versions = [row for row in store.list() if row["kind"] == "model"]
            self.assertEqual([row["version"] for row in versions], [1, 2])
            first = store.read("model", versions[0]["id"])
            new = result.prepared.other.drop(*report.labels)
            values = infer_table(new, first)
            self.assertEqual(
                values.columns, ["原行号", "预测_供暖能耗", "预测_制冷能耗"]
            )
            self.assertTrue(values.drop("原行号").equals(table[values.columns[1:]]))

    def test_rolling_csv_preserves_both_targets_and_table_metadata(self):
        import numpy as np
        from sklearn.linear_model import LinearRegression
        from tests.test_cross_validation import workflow

        graph = workflow(
            {"type": "dataset.File@1", "params": {"file": "用量.csv"}},
            method="time_rolling_window",
            folds=3,
        )
        nodes = graph["nodes"]
        nodes["prep"]["params"] = {"target": ["电", "水"]}
        nodes["fit"]["params"] = {"task": "multioutput"}
        nodes["predict"]["inputs"]["data"] = "fit.predictions"
        with TemporaryDirectory() as folder:
            (Path(folder) / "用量.csv").write_text(
                "日,水,电\n" + "".join(f"{i},{i**2},{3 * i}\n" for i in range(1, 12)),
                encoding="utf-8",
            )
            session = WorkflowSession(directory=folder)
            report = session.run(graph, target="report")
            table = session.last_values["predict"]
            self.assertEqual(report.folds.height, 3)
            self.assertEqual(table["原行号"].to_list(), list(range(6, 12)))
            # 每折只用前 5 天的数据，预测接下来的 2 天。
            x = np.arange(1, 12)[:, None]
            y = np.column_stack([3 * x, x**2])
            expected = []
            for end in (5, 7, 9):
                model = LinearRegression().fit(x[end - 5 : end], y[end - 5 : end])
                expected.extend(model.predict(x[end : end + 2]))
            np.testing.assert_allclose(
                table[["预测_电", "预测_水"]].to_numpy(), expected
            )
            part = result_table(table, table="table", fold=2)
            subset = changed_columns(part, part.drop("折号"))
            saved = load_data(save_data(head(subset.clone(), 2), directory=folder))
            self.assertEqual(saved.task, "multioutput")
            self.assertEqual(saved.labels, ("电", "水"))
            self.assertEqual(
                evaluate_table(saved).metrics, evaluate_table(part).metrics
            )
