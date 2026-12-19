"""训练模型的两个出口可独立使用，预测新数据无需验证表。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from polars.testing import assert_frame_equal

from package.runtime.engine import run
from package.shared._error import NodeError


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class PredictionFlowTests(unittest.TestCase):
    def setUp(self):
        self.nodes = {
            "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "raw"},
                "params": {"target": "target"},
            },
            "prep": {
                "type": "table.Prepare@1",
                "inputs": {"data": "cut.first", "other": "cut.second"},
            },
            "fit": {
                "type": "table.Fit@1",
                "inputs": {"data": "prep"},
                "params": {"algorithm": "tree"},
            },
            "valid": {"type": "table.Predict@1", "inputs": {"data": "fit"}},
            "infer": {
                "type": "table.Infer@1",
                "inputs": {"model": "fit.fitted", "data": "cut.second"},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def test_prediction_output_reuses_held_out_rows(self):
        result = run(self.graph, target="fit")
        self.assertNotIn("predictions", vars(result))
        actual = result.prepared.other
        table = result.predictions
        self.assertIs(table, result.predictions)
        self.assertEqual(table["实际值"].to_list(), actual["target"].to_list())
        self.assertEqual(table["原行号"].to_list(), actual.row_ids.to_list())
        self.assertEqual(table.height, 30)
        assert_frame_equal(table, run(self.graph, target="fit.predictions"))
        assert_frame_equal(table, run(self.graph, target="valid"))
        assert_frame_equal(table.drop("实际值"), run(self.graph, target="infer"))

    def test_predict_a_new_file_without_target_or_validation_set(self):
        self.nodes["raw"] = {"type": "dataset.File@1", "params": {"file": "旧.csv"}}
        self.nodes["fit"]["inputs"]["data"] = "raw"
        self.nodes["fit"]["params"] = {
            "algorithm": "linear",
            "target": "金额",
            "task": "regression",
        }
        self.nodes["extra"] = {
            "type": "dataset.File@1",
            "params": {"file": "新.csv", "text_columns": "编号"},
        }
        self.nodes["infer"]["inputs"] = {"data": "extra", "model": "fit"}
        self.nodes["infer"]["params"] = {"id_column": "编号"}
        with TemporaryDirectory() as root:
            (Path(root) / "旧.csv").write_text(
                "数量,金额\n1,5\n2,10\n3,15\n", encoding="utf-8"
            )
            (Path(root) / "新.csv").write_text(
                "编号,数量\n0003,6\n0001,4\n", encoding="utf-8"
            )
            table = run(self.graph, target="infer", directory=root)
            self.assertEqual(table["编号"].to_list(), ["0003", "0001"])
            self.assertAlmostEqual(table["预测值"][0], 30)
            self.assertAlmostEqual(table["预测值"][1], 20)

    def test_single_input_only_predicts_rows_in_that_input(self):
        del self.nodes["prep"]["inputs"]["other"]
        model = run(self.graph, target="fit")
        rows = model.predictions
        self.assertEqual(rows.height, 120)
        self.assertEqual(rows["折号"].n_unique(), 5)
        self.assertEqual(rows["原行号"].to_list(), sorted(model.prepared.data.row_ids))
        self.assertTrue(
            set(rows["原行号"]).isdisjoint(run(self.graph, target="cut.second").row_ids)
        )

    def test_invalid_oof_count_does_not_block_inference(self):
        del self.nodes["prep"]["inputs"]["other"]
        self.nodes["fit"]["params"]["oof_folds"] = 41
        with self.assertRaises(NodeError) as caught:
            run(self.graph, target="fit.predictions")
        self.assertEqual(caught.exception.node_id, "fit")
        self.assertEqual(caught.exception.field, "oof_folds")
        self.assertEqual(caught.exception.code, "TOO_FEW_ROWS_PER_CLASS")
        self.assertEqual(run(self.graph, target="infer").height, 30)
