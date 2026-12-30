"""保存画布中已计算的模型和规则，检查输出文件与运行结果的边界。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import polars as pl

from package.runtime.artifacts import load_model, load_preprocessor
from package.runtime.artifacts.model.result import model_kind, save_model_result
from package.runtime.kernel import LocalKernel
from package.shared._error import GmlError
from package.shared.preprocessing import prepare
from package.shared.training import train


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class SaveModelResultTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_save_from_overview_and_ports_without_predicting(self):
        data = pl.DataFrame({"x": range(8), "target": [0, 1] * 4})
        fit = train(data, algorithm="tree")
        self.assertIsNone(model_kind(data))
        with patch.object(
            type(fit.model), "fit", side_effect=AssertionError("重复拟合")
        ):
            for value in (fit, fit.fitted):
                self.assertEqual(model_kind(value), "model")
                folder = save_model_result(value, directory=self.root)
                saved = load_model(folder)
                self.assertNotIn("prepared", vars(saved))
                self.assertNotIn("predictions", vars(saved))
            for value in (fit.prepared, fit.prepared.rules):
                self.assertEqual(model_kind(value), "preprocessor")
                folder = save_model_result(value, directory=self.root)
                self.assertEqual(load_preprocessor(folder).columns, ["x"])
                self.assertFalse((folder / "model.joblib").exists())
        self.assertNotIn("predictions", vars(fit))

    def test_save_per_column_preprocessor(self):
        data = pl.DataFrame({"金额": [10, 20, None], "数量": [1, 2, 3]})
        features = prepare(
            data, column_rules={"金额": {"fill": "zero", "formula": "x - mean"}}
        )
        folder = save_model_result(features.rules, directory=self.root)
        restored = load_preprocessor(folder)
        other = pl.DataFrame({"金额": [None, 40], "数量": [4, 5]})
        self.assertTrue(restored.transform(other).equals(features.transform(other)))
        self.assertEqual(restored.transform(other)["金额"].to_list(), [-10, 30])

    def test_save_by_run_id_after_training_file_is_removed(self):
        path = self.root / "训练.csv"
        path.write_text("x,target\n0,0\n1,0\n2,1\n3,1\n", encoding="utf-8")
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.File@1", "params": {"file": path.name}},
                "prep": {"type": "table.Prepare@1", "inputs": {"data": "raw"}},
                "fit": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "prep"},
                    "params": {"algorithm": "tree"},
                },
            },
        }
        with LocalKernel(directory=self.root, output_directory=self.root) as kernel:
            run = kernel.request("run-all", {"workspace": "local", "graph": graph})
            path.unlink()
            request = {"workspace": "local", "runId": run["runId"]}
            with self.assertRaises(GmlError):
                kernel.request("save", {**request, "target": "raw", "kind": "model"})
            self.assertFalse(list(self.root.iterdir()))
            model = kernel.request(
                "save", {**request, "target": "fit", "kind": "model"}
            )
            rules = kernel.request(
                "save", {**request, "target": "prep", "kind": "preprocessor"}
            )
        self.assertIn("model.joblib", model["files"])
        self.assertNotIn("model.joblib", rules["files"])
        self.assertNotEqual(model["folder"], rules["folder"])
        new = pl.DataFrame({"x": [0, 3]})
        self.assertEqual(list(load_model(model["folder"]).predict(new)), [0, 1])
        self.assertEqual(
            load_preprocessor(rules["folder"]).transform(new).shape, (2, 1)
        )
