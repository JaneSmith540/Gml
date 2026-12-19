"""从同一个切分任务取两份结果，分别预览、再次划分或追加。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.nodes.file.execute import read_table
from package.nodes.split.execute import split_table
from package.runtime.engine import run
from package.shared._error import NodeError


class SplitWorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "样本.csv").write_text(
            "编号\n" + "".join(f"{i}\n" for i in range(1, 31)), encoding="utf-8"
        )
        self.nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
            "cut": {"type": "table.Split@1", "inputs": {"data": "raw"}},
            "head": {
                "type": "table.FirstRows@1",
                "inputs": {"data": "cut.first"},
                "params": {"count": 10},
            },
            "again": {"type": "table.Split@1", "inputs": {"data": "head"}},
            "all": {
                "type": "table.Stack@1",
                "inputs": {"left": "cut.first", "right": "cut.second"},
            },
        }

    def result(self, target):
        return run(
            {"schemaVersion": 1, "nodes": self.nodes},
            target=target,
            directory=self.root,
        )

    def test_bad_output_before_any_reads(self):
        with patch("package.nodes.catalog.read_table") as read:
            for bad in ("cut", "cut.third"):
                with self.subTest(bad=bad):
                    self.nodes["head"]["inputs"]["data"] = bad
                    with self.assertRaisesRegex(
                        NodeError, "cut.first.*cut.second"
                    ) as caught:
                        self.result("head")
                    self.assertEqual(
                        (caught.exception.node_id, caught.exception.port),
                        ("head", "data"),
                    )
            for bad in ("cut.", "cut.__class__", "cut.first.height", "raw.columns"):
                with self.subTest(bad=bad), self.assertRaises(NodeError) as caught:
                    self.result(bad)
                self.assertEqual(caught.exception.field, "target")
            read.assert_not_called()

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_shared_split_runs_only_once(self):
        with (
            patch("package.nodes.catalog.read_table", wraps=read_table) as read,
            patch("package.nodes.catalog.split_table", wraps=split_table) as split,
        ):
            both = self.result("all")
        read.assert_called_once()
        split.assert_called_once()
        self.assertEqual(sorted(both["编号"].to_list()), list(range(1, 31)))
        self.assertFalse(hasattr(both, "row_ids"))

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_target_and_second_split(self):
        cut = self.result("cut")
        self.assertTrue(self.result("cut.second").equals(cut.second))
        self.assertEqual(cut.second.height, 6)
        again = self.result("again")
        self.assertEqual((again.first.height, again.second.height), (8, 2))
        for part in (again.first, again.second):
            self.assertEqual(part.row_ids.to_list(), part["编号"].to_list())

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_iris_is_stratified_when_target_is_set(self):
        self.nodes["raw"] = {
            "type": "dataset.Sklearn@1",
            "params": {"dataset": "load_iris"},
        }
        self.nodes["cut"]["params"] = {"target": "target"}
        self.assertEqual(
            self.result("cut.second")["target"].value_counts()["count"].to_list(),
            [10, 10, 10],
        )
