"""从本地表或 sklearn 数据集的运行结果生成概览。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.nodes.catalog import bind
from package.shared._error import GmlError
from package.shared.profile import overview


def workflow(source):
    return {
        "schemaVersion": 1,
        "nodes": {"source": source},
    }


class ProfileWorkflowTests(unittest.TestCase):
    def test_local_csv_overview(self):
        graph = workflow({"type": "dataset.File@1", "params": {"file": "示例.csv"}})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "示例.csv"
            path.write_text("分数,组别\n3,甲\n,乙\n7,甲\n", encoding="utf-8")
            result = overview(run(graph, target="source", directory=folder)).head(1)
        self.assertEqual(result.rows(), [("分数", "Int64", 1, 1 / 3, 2, 3, 5, 7)])

    @unittest.skipUnless(find_spec("sklearn"), "未安装 sklearn 可选依赖")
    def test_iris_includes_target(self):
        graph = workflow(
            {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}}
        )
        result = overview(run(graph, target="source"))
        self.assertEqual(result.height, 5)
        self.assertEqual(result["列名"][-1], "target")
        self.assertEqual(result["唯一值数"][-1], 3)

    def test_profile_is_not_a_registered_node(self):
        with self.assertRaises(GmlError) as caught:
            bind("table.Profile@1")
        self.assertEqual(caught.exception.code, "UNKNOWN_NODE_TYPE")
