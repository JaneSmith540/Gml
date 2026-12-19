"""将多个预测出口合并为一张训练表，也能接入顺序不同的本地表。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


def merge(*tables):
    return {
        "type": "table.Merge@1",
        "inputs": {"tables": list(tables)},
        "params": {"align": "auto"},
    }


class MergeWorkflowTests(unittest.TestCase):
    def test_local_files_match_by_row_id_in_first_table_order(self):
        nodes = {
            "left": {"type": "dataset.File@1", "params": {"file": "地点.csv"}},
            "right": {"type": "dataset.File@1", "params": {"file": "天气.csv"}},
            "merged": merge("left", "right"),
        }
        with TemporaryDirectory() as folder:
            (Path(folder) / "地点.csv").write_text(
                "原行号,城市\n2,上海\n1,北京\n", encoding="utf-8"
            )
            (Path(folder) / "天气.csv").write_text(
                "原行号,温度,天气\n1,18,晴\n2,25,雨\n", encoding="utf-8"
            )
            result = run(
                {"schemaVersion": 1, "nodes": nodes}, target="merged", directory=folder
            )
        self.assertEqual(result.columns, ["原行号", "城市", "温度", "天气"])
        self.assertEqual(result.rows(), [(2, "上海", 25, "雨"), (1, "北京", 18, "晴")])

    def test_invalid_connections_point_to_the_receiving_port_before_reading_files(self):
        train = {"type": "table.Fit@1", "inputs": {"data": ["a", "b"]}}
        for node, port, code in (
            (train, "data", "SINGLE_TABLE_REQUIRED"),
            (merge("a"), "tables", "TOO_FEW_INPUTS"),
            (merge("a", "b.missing"), "tables", "UNKNOWN_OUTPUT"),
        ):
            nodes = {
                "a": {"type": "dataset.File@1"},
                "b": {"type": "dataset.File@1"},
                "step": node,
            }
            with self.subTest(code=code), self.assertRaises(NodeError) as caught:
                run({"schemaVersion": 1, "nodes": nodes}, target="step")
            error = caught.exception
            self.assertEqual(
                (error.node_id, error.port, error.code), ("step", port, code)
            )

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_fourth_model_uses_three_sets_of_out_of_fold_predictions(self):
        nodes = {
            "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "merged": merge("a.predictions", "b.predictions", "c.predictions"),
            "fourth": {
                "type": "table.Fit@1",
                "inputs": {"data": "merged"},
                "params": {"target": "实际值", "exclude": "原行号,折号"},
            },
        }
        for key, algorithm in (("a", "linear"), ("b", "tree"), ("c", "forest")):
            nodes[key] = {
                "type": "table.Fit@1",
                "inputs": {"data": "raw"},
                "params": {"algorithm": algorithm},
            }
        nodes["c"]["params"]["kwargs"] = {"n_estimators": 5}
        graph = {"schemaVersion": 1, "nodes": nodes}
        fitted = run(graph, target="fourth.fitted")
        data = fitted.prepared.data
        outputs = ["预测值", "概率_0", "概率_1", "概率_2"]
        features = [
            name + suffix for suffix in ("", " (2)", " (3)") for name in outputs
        ]
        self.assertCountEqual(data.columns, ["原行号", "实际值", "折号", *features])
        self.assertEqual(data["原行号"].to_list(), list(range(1, 151)))
        self.assertCountEqual(data["折号"].to_list(), list(range(1, 6)) * 30)
        self.assertEqual(fitted.task, "classification")
        self.assertCountEqual(fitted.prepared.train.columns, features)
        self.assertEqual(fitted.model.n_features_in_, 12)

        # 逐列比对，防止并行完成顺序改变列名或把同一份预测重复拼接。
        for key, suffix in (("a", ""), ("b", " (2)"), ("c", " (3)")):
            expected = run(graph, target=f"{key}.predictions")
            for name in expected.columns:
                column = name + suffix if name in outputs else name
                self.assertTrue(data[column].equals(expected[name]), column)
