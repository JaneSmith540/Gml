"""从 JSON 运行结果保存工件，再从磁盘恢复并预测。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.runtime.artifacts import save_artifacts
from package.runtime.engine import run
from package.shared._error import GmlError


class SaveTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_unknown_result_does_not_create_files(self):
        with self.assertRaises(GmlError) as caught:
            save_artifacts(123, directory=self.root)
        self.assertEqual(caught.exception.code, "UNSUPPORTED_ARTIFACT")
        self.assertFalse(list(self.root.iterdir()))

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_repeat_save_and_failed_write(self):
        import joblib
        from package.nodes.infer.execute import infer_table

        nodes = {
            "iris": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "fit": {"type": "table.Fit@1", "inputs": {"data": "iris"}},
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        model = run(graph, target="fit.fitted")
        new = run(graph, target="iris").head(3).drop("target")
        first = save_artifacts(model, directory=self.root)
        second = save_artifacts(model.preprocessor, directory=self.root)
        self.assertNotEqual(first, second)
        self.assertEqual(
            {p.name for p in second.iterdir()}, {"preprocessor.joblib", "metadata.json"}
        )
        metadata = json.loads((first / "metadata.json").read_text("utf-8"))
        self.assertEqual(metadata["files"], ["model.joblib", "preprocessor.joblib"])
        self.assertEqual(metadata["train_rows"], 150)
        restored = joblib.load(first / "model.joblib")
        self.assertTrue(infer_table(new, restored).equals(infer_table(new, model)))
        with (
            patch("package.runtime.artifacts.save._write_json", side_effect=OSError),
            self.assertRaises(GmlError) as caught,
        ):
            save_artifacts(model, directory=self.root)
        self.assertEqual(caught.exception.code, "ARTIFACT_WRITE_FAILED")
        self.assertEqual(set(self.root.iterdir()), {first, second})
