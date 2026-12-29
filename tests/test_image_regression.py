"""用不同亮度的色块检查图像回归和模型复用。"""

from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.training import train
from tests.test_image_classification import _image


@unittest.skipUnless(
    find_spec("sklearn") and find_spec("PIL"), "需要 sklearn 和 Pillow"
)
class ImageRegressionTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "图片": [_image("black"), _image("white")] * 3,
                "文件名": [f"{i}.png" for i in range(6)],
                "目标值": [0, 100] * 3,
            }
        )
        self.params = dict(
            task="image_regression", image_column="图片", target="目标值"
        )

    def test_predict_intermediate_values_from_pixels_alone(self):
        # 训练时只有两种整数标签，灰色图片应得到介于两者之间的连续值。
        valid = pl.DataFrame(
            {"图片": [_image("#666666"), _image("#cccccc")], "目标值": [41, 78]}
        )
        result = train(self.data, other=valid, **self.params)
        self.assertEqual(result.model_id, "PixelRidge")
        self.assertEqual(result.requested_task, "image_regression")
        self.assertEqual(result.task, "regression")
        rows = result.predictions
        self.assertEqual(rows.columns, ["原行号", "实际值", "预测值"])
        first, second = rows["预测值"]
        self.assertAlmostEqual(first, 40, delta=1)
        self.assertAlmostEqual(second, 80, delta=1)
        report = evaluate_table(rows)
        self.assertEqual(report.task, "regression")
        self.assertAlmostEqual(
            report.metrics["mae"], (abs(first - 41) + abs(second - 78)) / 2
        )
        with TemporaryDirectory() as folder:
            saved = load_model(save_model(result.fitted, directory=folder))
            predicted = infer_table(valid.select("图片"), saved)
            self.assertTrue(predicted.equals(rows.drop("实际值")))

    def test_refit_keeps_regularization_and_row_order(self):
        def predictions(alpha):
            definition = define_model(algorithm="PixelRidge", kwargs={"alpha": alpha})
            return train(self.data, definition, oof_folds=3, **self.params).predictions

        rows = predictions(1)
        self.assertEqual(rows["原行号"].to_list(), list(range(1, 7)))
        self.assertEqual(rows["折号"].n_unique(), 3)
        self.assertTrue(rows["预测值"].is_finite().all())
        self.assertFalse(rows["预测值"].equals(predictions(100)["预测值"]))

    def test_rejects_text_targets_and_image_classifiers(self):
        with self.assertRaises(GmlError) as error:
            train(self.data.with_columns(pl.lit("暗").alias("目标值")), **self.params)
        self.assertEqual(error.exception.code, "NON_NUMERIC_TARGET")
        with self.assertRaises(GmlError) as error:
            train(self.data, algorithm="PixelLogisticRegression", **self.params)
        self.assertEqual(error.exception.code, "ALGORITHM_TASK_MISMATCH")
