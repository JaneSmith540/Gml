"""验证模型工件只带预测所需的状态，并复用训练时的规则。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if find_spec("sklearn") is None:
    raise unittest.SkipTest("未安装 sklearn 可选依赖，跳过模型保存测试")

import joblib
import polars as pl
from polars.testing import assert_frame_equal

from package.nodes.infer.execute import infer_table
from package.nodes.prepare.execute import prepare_table
from package.nodes.split.execute import split_table
from package.nodes.train.execute import fit_table

from .save import write_model


class ModelArtifactTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.data = pl.DataFrame(
            {
                "价格": [10.0, None, 30.0, 40.0] * 3,
                "门店": ["甲", "乙", None, "甲"] * 3,
                "备注": [f"原始数据-{i}" for i in range(12)],
                "标签": [0, 1, 0, 1] * 3,
            }
        )
        self.new = pl.DataFrame({"门店": ["未见过的门店", "甲"], "价格": [20.0, None]})

    def check_compact(self, rules, original):
        for name in ("data", "train", "other", "valid", "fold_source"):
            self.assertFalse(hasattr(rules, name))
        self.assertEqual(rules.columns, original.train.columns)
        self.assertEqual(rules.train_rows, original.train.height)
        assert_frame_equal(rules.transform(self.new), original.transform(self.new))

    def test_preprocessor_alone_reuses_all_steps(self):
        initial = prepare_table(
            self.data, self.new, target="标签", exclude="备注", numeric="mean"
        )
        prepared = prepare_table(initial, minmax=True)
        metadata = write_model(self.folder, prepared.rules)
        saved = joblib.load(self.folder / "preprocessor.joblib")
        self.assertFalse((self.folder / "model.joblib").exists())
        self.check_compact(saved, prepared)
        self.assertEqual(len(saved.steps), 2)
        self.assertEqual(metadata["features"], ["价格", "门店"])
        self.assertEqual(metadata["feature_names"], prepared.train.columns)
        self.assertEqual(metadata["steps"][0]["numeric"], "mean")
        self.assertIn("可信", metadata["warning"])
        self.assertIn("scikit-learn", metadata["versions"])
        self.assertNotIn(
            "原始数据-", json.dumps(metadata, ensure_ascii=False, allow_nan=False)
        )

    def test_saved_formula_uses_training_statistics(self):
        prepared = prepare_table(
            self.data, target="标签", exclude="备注", formula="x - median"
        )
        write_model(self.folder, prepared.rules)
        saved = joblib.load(self.folder / "preprocessor.joblib")
        self.check_compact(saved, prepared)
        self.assertEqual(saved.transform(self.new)["价格"].to_list(), [-10, 0])

    def test_model_keeps_current_fold_without_the_raw_rows_or_cached_predictions(self):
        cut = split_table(self.data, method="kfold", folds=3, fold=2, target="标签")
        rules = prepare_table(cut.first, cut.second, exclude="备注")
        model = fit_table(rules, algorithm="tree")
        cached = model.predictions
        expected = infer_table(self.new, model)
        with patch.object(
            type(model.model), "fit", side_effect=AssertionError("多余的拟合")
        ):
            metadata = write_model(self.folder, model.fitted)
        saved = joblib.load(self.folder / "model.joblib")
        self.assertEqual(metadata["model"], "DecisionTreeClassifier")
        self.assertEqual(metadata["task"], "classification")
        self.assertEqual(metadata["target"], "标签")
        self.assertEqual(metadata["train_rows"], 8)
        self.assertIs(model.predictions, cached)
        self.assertEqual(cached.height, 12)
        self.assertNotIn("predictions", vars(saved))
        self.assertIs(model.prepared.data, cut.first)
        self.assertIs(model.prepared.other, cut.second)
        self.check_compact(saved.preprocessor, rules)
        self.check_compact(joblib.load(self.folder / "preprocessor.joblib"), rules)
        assert_frame_equal(infer_table(self.new, saved), expected)

    def test_saving_does_not_request_predictions(self):
        model = fit_table(self.data, target="标签", exclude="备注", oof_folds=99)
        write_model(self.folder, model.fitted)
        self.assertNotIn("predictions", vars(model))
        restored = joblib.load(self.folder / "model.joblib")
        assert_frame_equal(
            infer_table(self.new, restored), infer_table(self.new, model)
        )
