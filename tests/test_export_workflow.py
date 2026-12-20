"""工作流只为本次目标依赖的导出拼图写文件。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


class ExportWorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "结果"
        self.out.mkdir()
        (self.root / "明细.csv").write_text("编号,值\n001,4\n002,9\n", encoding="utf-8")
        self.nodes = {
            "raw": {
                "type": "dataset.File@1",
                "params": {"file": "明细.csv", "text_columns": "编号"},
            },
            "save": {
                "type": "table.Export@1",
                "inputs": {"data": "raw"},
                "params": {"filename": "明细.csv"},
            },
            "sample": {
                "type": "table.FirstRows@1",
                "inputs": {"data": "save"},
                "params": {"count": 1},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def test_separate_directories_and_partial_execution(self):
        run(self.graph, target="raw", directory=self.root, output_directory=self.out)
        self.assertFalse(list(self.out.iterdir()))
        first = run(
            self.graph, target="sample", directory=self.root, output_directory=self.out
        )
        self.assertEqual(first.rows(), [("001", 4)])
        self.assertEqual(
            (self.out / "明细.csv").read_text("utf-8").splitlines(),
            ["编号,值", "001,4", "002,9"],
        )

    def test_workflow_cannot_specify_a_directory(self):
        for extra, code in (
            ({}, "OUTPUT_REQUIRED"),
            ({"output_directory": str(self.out)}, "UNKNOWN_PARAMETER"),
        ):
            self.nodes["save"]["params"].update(extra)
            with self.assertRaises(NodeError) as caught:
                run(self.graph, target="save", directory=self.root)
            self.assertEqual(
                (caught.exception.node_id, caught.exception.code), ("save", code)
            )
        self.assertFalse(list(self.out.iterdir()))
