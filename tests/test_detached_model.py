"""只保留模型时，训练数据、验证数据和缓存预测都可独立释放。"""

import gc
from importlib.util import find_spec
import json
import unittest
import weakref

import polars as pl
from polars.testing import assert_frame_equal

from package.nodes.infer.execute import infer_table
from package.nodes.prepare.execute import prepare_table
from package.nodes.prepare.preview import preview as preview_rules
from package.shared._error import GmlError
from package.nodes.split.execute import split_table
from package.nodes.train.execute import fit_table
from package.nodes.train.preview import preview
from package.runtime.engine import run


def train_and_release():
    """离开函数后，调用方只保留模型和用于观察内存释放的弱引用。"""
    raw = pl.DataFrame({"x": range(12), "target": [0] * 6 + [1] * 6})
    cut = split_table(raw, target="target", method="kfold", folds=3, fold=2)
    features = prepare_table(cut.first, cut.second)
    result = fit_table(features, algorithm="tree")
    refs = {
        "分折原表": weakref.ref(cut.first.fold_source.data),
        "训练切片": weakref.ref(features.data),
        "验证切片": weakref.ref(features.other),
        "训练特征": weakref.ref(features.train),
        "验证特征": weakref.ref(features.valid),
        "缓存预测": weakref.ref(result.predictions),
    }
    return result.fitted, refs


def iris_graph():
    return {
        "schemaVersion": 1,
        "nodes": {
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
            "fit": {"type": "table.Fit@1", "inputs": {"data": "prep"}},
            "valid": {"type": "table.Predict@1", "inputs": {"data": "fit.fitted"}},
        },
    }


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class DetachedModelTests(unittest.TestCase):
    def test_fitted_model_survives_after_training_tables_are_released(self):
        model, refs = train_and_release()
        gc.collect()
        for label, ref in refs.items():
            self.assertIsNone(ref(), label)
        new = pl.DataFrame({"x": [11, 0]})
        self.assertEqual(list(model.predict(new)), [1, 0])
        self.assertEqual(infer_table(new, model)["预测值"].to_list(), [1, 0])
        self.assertEqual(model.preprocessor.train_rows, 8)

    def test_predict_reports_the_data_port_on_invalid_input(self):
        model, _ = train_and_release()
        for frame in (pl.DataFrame({"x": []}), pl.DataFrame({"y": [2]})):
            with self.assertRaises(GmlError) as caught:
                model.predict(frame)
            self.assertEqual(caught.exception.port, "data")

    def test_model_preview_and_separate_rules_use_the_same_features(self):
        graph = iris_graph()
        model = run(graph, target="fit.fitted")
        rules = run(graph, target="prep.rules")
        info = preview(model)
        self.assertEqual(preview_rules(rules)["columns"], info["columns"])
        self.assertEqual(preview_rules(rules)["rows"], 120)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["rows"], 120)
        self.assertEqual(info["target"], "target")
        self.assertEqual(info["columns"], list(rules.columns))
        new = run(graph, target="cut.second").drop("target")
        assert_frame_equal(rules.transform(new), model.preprocessor.transform(new))

    def test_validation_reads_same_table_from_model_and_prediction_ports(self):
        graph = iris_graph()
        result = run(graph, target="fit")
        self.assertIsNot(result.fitted, result)
        self.assertNotIn("predictions", vars(result))
        self.assertEqual(preview(result.fitted), preview(result))
        self.assertNotIn("predictions", vars(result))
        assert_frame_equal(run(graph, target="valid"), result.predictions)
        self.assertEqual(preview(result.predictions)["total"], 30)
        self.assertEqual(graph["nodes"]["valid"]["inputs"]["data"], "fit.fitted")
        graph["nodes"]["valid"]["inputs"]["data"] = "fit.predictions"
        assert_frame_equal(run(graph, target="valid"), result.predictions)
        assert_frame_equal(run(graph, target="fit.predictions"), result.predictions)
