"""从运行编号保存指定的表格，分页不限制保存行数。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.artifacts import load_data
from package.runtime.kernel import LocalKernel
from package.shared._error import GmlError


class SaveTableTests(unittest.TestCase):
    def test_save_keeps_snapshot_and_validates_scope(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source = root / "编号.csv"
        source.write_text(
            "编号\n" + "".join(f"{i:03d}\n" for i in range(38)), encoding="utf-8"
        )
        kernel = self.enterContext(LocalKernel(directory=root, output_directory=root))
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {
                    "type": "dataset.File@1",
                    "params": {"file": source.name, "text_columns": "编号"},
                }
            },
        }
        result = kernel.request("run", {"graph": graph, "target": "source"})
        request = {
            "runId": result["runId"],
            "kind": "data",
            "target": "source",
            "table": "table",
        }
        source.unlink()
        for field, value in [
            ("directory", ".."),
            ("transfer", "."),
            ("workspace", "local"),
            ("runId", "expired"),
            ("target", "missing"),
            ("kind", "model"),
            ("table", "first"),
            ("fold", 2),
            ("offset", 25),
        ]:
            with self.subTest(field=field), self.assertRaises(GmlError):
                kernel.request("save", {**request, field: value})
        self.assertFalse(list(root.iterdir()))
        first = kernel.request("save", request)
        second = kernel.request("save", request)
        self.assertNotEqual(first["folder"], second["folder"])
        self.assertIn("metadata.json", first["files"])
        self.assertEqual(
            load_data(first["folder"])["编号"].to_list(),
            [f"{i:03d}" for i in range(38)],
        )
        page = kernel.request("page", {"runId": result["runId"], "offset": 25})
        self.assertEqual(page["preview"]["tables"][0]["rows"][0], ["025"])
