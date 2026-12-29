"""用色卡和商品描述检查图文联合回归。"""

from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.training import train
from tests.test_image_classification import _image


@unittest.skipUnless(
    find_spec("sklearn") and find_spec("PIL"), "需要 sklearn 和 Pillow"
)
class ImageTextRegressionTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "色卡": ([_image("black")] * 2 + [_image("white")] * 2) * 4,
                "描述": ["单件", "套装"] * 8,
                "价格": [10, 30, 20, 40] * 4,
            }
        )
        self.params = dict(
            task="image_text_regression",
            image_column="色卡",
            text_column="描述",
            target="价格",
        )

    def test_both_inputs_affect_price_after_save(self):
        valid = pl.DataFrame(
            {
                "色卡": [_image("gray")] * 2 + [_image("white")],
                "描述": ["单件", "套装", "套装"],
                "价格": [15, 35, 40],
            }
        )
        result = train(self.data, other=valid, **self.params)
        self.assertEqual(result.model_id, "PixelTfidfRidge")
        self.assertEqual(result.task, "regression")
        rows = result.predictions
        self.assertEqual(rows.columns, ["原行号", "实际值", "预测值"])
        single, pair, white_pair = rows["预测值"]
        self.assertLess(single, pair)
        self.assertLess(pair, white_pair)
        with TemporaryDirectory() as folder:
            saved = load_model(save_model(result.fitted, directory=folder))
            predicted = infer_table(valid.select("描述", "色卡"), saved)
            self.assertTrue(predicted.equals(rows.drop("实际值")))

    def test_folds_keep_alpha_and_exclude_held_out_prices(self):
        def predictions(data, alpha):
            model = define_model(algorithm="PixelTfidfRidge", kwargs={"alpha": alpha})
            return train(data, model, oof_folds=2, **self.params).predictions

        rows = predictions(self.data, 1)
        self.assertEqual(rows["原行号"].to_list(), list(range(1, 17)))
        self.assertEqual(rows["折号"].n_unique(), 2)
        self.assertFalse(rows["预测值"].equals(predictions(self.data, 100)["预测值"]))
        # 改动首行的实际价格，不应影响对这行的折外预测。
        changed = self.data.clone()
        changed[0, "价格"] = 999
        self.assertAlmostEqual(rows["预测值"][0], predictions(changed, 1)["预测值"][0])

    def test_rejects_text_targets_and_image_text_classifiers(self):
        with self.assertRaises(GmlError) as error:
            train(self.data.with_columns(pl.lit("贵").alias("价格")), **self.params)
        self.assertEqual(error.exception.code, "NON_NUMERIC_TARGET")
        with self.assertRaises(GmlError) as error:
            train(self.data, algorithm="PixelTfidfLogisticRegression", **self.params)
        self.assertEqual(error.exception.code, "ALGORITHM_TASK_MISMATCH")
