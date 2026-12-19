"""用同一块「划分数据」切换验证方式和当前折。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.nodes.split.preview import preview
from package.runtime.engine import run
from package.shared._error import NodeError


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class FoldWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.params = {"method": "kfold", "folds": 5, "target": "target"}
        self.nodes = {
            "source": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "source"},
                "params": self.params,
            },
            "sample": {
                "type": "table.FirstRows@1",
                "inputs": {"data": "cut.second"},
                "params": {"count": 3},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def test_all_iris_rows_appear_once_and_the_two_ports_move_together(self):
        result = run(self.graph, target="cut")
        self.assertEqual((result.fold, result.folds), (1, 5))
        rows = []
        for i in range(1, 6):
            parts = result.for_fold(i)
            self.assertIs(parts.fold_plan, result.fold_plan)
            self.assertEqual((parts.first.height, parts.second.height), (120, 30))
            self.assertFalse(set(parts.first.row_ids) & set(parts.second.row_ids))
            self.assertEqual(
                parts.second["target"].value_counts()["count"].to_list(), [10] * 3
            )
            rows.extend(parts.second.row_ids)
        self.assertEqual(sorted(rows), list(range(1, 151)))
        self.params["fold"] = 4
        fourth = result.for_fold(4)
        page = preview(fourth, limit=1)
        self.assertEqual((page["fold"], page["folds"]), (4, 5))
        self.assertEqual(page["second"]["rows"], [list(fourth.second.row(0))])
        self.assertTrue(run(self.graph, target="cut.first").equals(fourth.first))
        self.assertTrue(run(self.graph, target="sample").equals(fourth.second.head(3)))

    def test_rolling_window_uses_local_row_order_without_rereading(self):
        self.nodes["source"] = {
            "type": "dataset.File@1",
            "params": {"file": "流水.csv"},
        }
        self.params.update(method="time_rolling_window", folds=3, fold=2)
        with TemporaryDirectory() as folder:
            (Path(folder) / "流水.csv").write_text(
                "时刻,target\n" + "".join(f"{i},{i % 2}\n" for i in range(1, 12)),
                encoding="utf-8",
            )
            result = run(self.graph, target="cut", directory=folder)
        self.assertEqual(result.first["时刻"].to_list(), [3, 4, 5, 6, 7])
        self.assertEqual(result.second["时刻"].to_list(), [8, 9])
        self.assertEqual(result.for_fold(3).second["时刻"].to_list(), [10, 11])

    def test_invalid_fold_explains_which_setting_to_change(self):
        for key, value in (("fold", 6), ("folds", 51)):
            self.params[key] = value
            with self.subTest(key=key), self.assertRaises(NodeError) as caught:
                run(self.graph, target="cut.second")
            self.assertEqual(
                (caught.exception.node_id, caught.exception.field), ("cut", key)
            )
            del self.params[key]
