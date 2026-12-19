"""把列概览接到本地表或 sklearn 数据集之后。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


def workflow(source):
    return {
        "schemaVersion": 1,
        "nodes": {
            "source": source,
            "profile": {"type": "table.Profile@1", "inputs": {"data": "source"}},
            "sample": {
                "type": "table.FirstRows@1",
                "inputs": {"data": "profile"},
                "params": {"count": 1},
            },
        },
    }


class ProfileWorkflowTests(unittest.TestCase):
    def test_local_csv_profile_feeds_a_table_node(self):
        graph = workflow({"type": "dataset.File@1", "params": {"file": "示例.csv"}})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "示例.csv"
            path.write_text("分数,组别\n3,甲\n,乙\n7,甲\n", encoding="utf-8")
            result = run(graph, target="sample", directory=folder)
        self.assertEqual(result.rows(), [("分数", "Int64", 1, 1 / 3, 2, 3, 5, 7)])

    @unittest.skipUnless(find_spec("sklearn"), "未安装 sklearn 可选依赖")
    def test_iris_includes_target(self):
        graph = workflow(
            {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}}
        )
        result = run(graph, target="profile")
        self.assertEqual(result.height, 5)
        self.assertEqual(result["列名"][-1], "target")
        self.assertEqual(result["唯一值数"][-1], 3)

    def test_missing_input_reports_the_profile_node(self):
        graph = workflow({"type": "dataset.File@1"})
        graph["nodes"]["profile"]["inputs"] = {}
        with self.assertRaises(NodeError) as caught:
            run(graph, target="sample")
        self.assertEqual(caught.exception.node_id, "profile")
        self.assertEqual(caught.exception.port, "data")
