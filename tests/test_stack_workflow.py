"""从两个本地文件读取数据、按行追加，再接到下游拼图。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.runtime.engine import run
from package.shared._error import NodeError


class StackWorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.nodes = {
            "a": {"type": "dataset.File@1", "params": {"file": "一.csv"}},
            "b": {"type": "dataset.File@1", "params": {"file": "二.tsv"}},
            "all": {"type": "table.Stack@1", "inputs": {"left": "a", "right": "b"}},
            "sample": {
                "type": "table.FirstRows@1",
                "inputs": {"data": "all"},
                "params": {"count": 2},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}
        (self.root / "一.csv").write_text("编号,分数\n1,10\n", encoding="utf-8")

    def test_two_sources_and_downstream_preview(self):
        (self.root / "二.tsv").write_text(
            "分数\t编号\n12\t2\n14\t3\n", encoding="utf-8"
        )
        sample = run(self.graph, target="sample", directory=self.root)
        self.assertEqual(sample.rows(), [(1, 10), (2, 12)])

    def test_error_identifies_stack_and_can_be_corrected(self):
        (self.root / "二.tsv").write_text("编号\t备注\n2\t待查\n", encoding="utf-8")
        with self.assertRaises(NodeError) as caught:
            run(self.graph, target="sample", directory=self.root)
        self.assertEqual(caught.exception.node_id, "all")
        self.assertEqual(caught.exception.code, "COLUMN_MISMATCH")
        self.nodes["all"]["params"] = {"allow_missing": True}
        rows = run(self.graph, target="sample", directory=self.root)
        self.assertEqual(rows.rows(), [(1, 10, None), (2, None, "待查")])

    def test_missing_input_detected_before_read(self):
        del self.nodes["all"]["inputs"]["right"]
        with patch("package.nodes.catalog.read_table") as read:
            with self.assertRaises(NodeError) as caught:
                run(self.graph, target="all", directory=self.root)
            self.assertEqual(caught.exception.port, "right")
            read.assert_not_called()
