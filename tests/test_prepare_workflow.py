"""检查两个切片的接线、目标列传递和处理规则的复用。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


class FeatureFlowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        # 末尾两行只参加验证，具有极端值和新类别。
        (self.root / "数据.csv").write_text(
            "值,城市,销量\n1,甲,12\n2,乙,14\n3,甲,16\n4,乙,18\n100,丙,20\n200,丙,22\n",
            encoding="utf-8",
        )
        self.nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "数据.csv"}},
            "split": {
                "type": "table.Split@1",
                "inputs": {"data": "raw"},
                "params": {
                    "target": "销量",
                    "task": "regression",
                    "method": "time_rolling_window",
                    "folds": 2,
                    "fold": 2,
                },
            },
            "features": {
                "type": "table.Prepare@1",
                "inputs": {"data": "split.first", "other": "split.second"},
                "params": {"minmax": True},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_only_fit_on_first_slice(self):
        result = run(self.graph, target="features", directory=self.root)
        self.assertEqual(result.target, "销量")
        self.assertEqual(result.data.row_ids.to_list(), [3, 4])
        self.assertEqual(result.other.row_ids.to_list(), [5, 6])
        self.assertEqual(result.train["值"].to_list(), [0, 1])
        self.assertEqual(result.valid["值"].to_list(), [97, 197])
        self.assertEqual(result.train.width, 3)
        self.assertNotIn("销量", result.train.columns)
        self.assertEqual(result.train.columns, result.valid.columns)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_one_table_also_works(self):
        del self.nodes["features"]["inputs"]["other"]
        result = run(self.graph, target="features", directory=self.root)
        self.assertIsNone(result.valid)
        self.assertEqual(result.train.height, 2)

    def test_first_input_is_required(self):
        del self.nodes["features"]["inputs"]["data"]
        with self.assertRaises(NodeError) as caught:
            run(self.graph, target="features", directory=self.root)
        self.assertEqual(
            (caught.exception.node_id, caught.exception.port), ("features", "data")
        )
