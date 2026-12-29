"""根据商品描述预测价格，检查文本回归的模型、预测表和评估结果。"""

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


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class TextRegressionTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "商品描述": [
                    "小号纸杯",
                    "大号瓷碗",
                    "纸杯",
                    "瓷碗",
                    "纸杯套装",
                    "瓷碗套装",
                ],
                "价格": [10, 40] * 3,
            }
        )
        self.params = dict(
            task="text_regression", target="价格", text_column="商品描述"
        )

    def test_numeric_predictions_and_saved_model(self):
        # 训练价格只有两种取值，手动选择文本回归后仍按连续数值预测。
        valid = pl.DataFrame({"商品描述": ["便携纸杯", "家用瓷碗"], "价格": [12, 38]})
        result = train(self.data, other=valid, **self.params)
        self.assertEqual(result.model_id, "TfidfRidge")
        self.assertEqual(result.requested_task, "text_regression")
        self.assertEqual(result.task, "regression")
        rows = result.predictions
        self.assertEqual(rows["实际值"].to_list(), [12, 38])
        self.assertLess(rows["预测值"][0], rows["预测值"][1])
        report = evaluate_table(rows)
        self.assertEqual(report.task, "regression")
        self.assertAlmostEqual(
            report.metrics["mae"], (rows["预测值"] - valid["价格"]).abs().mean()
        )
        with TemporaryDirectory() as folder:
            saved = load_model(save_model(result.fitted, directory=folder))
            predicted = infer_table(valid.select("商品描述"), saved)
            self.assertTrue(predicted.equals(rows.drop("实际值")))

    def test_definition_controls_fold_predictions(self):
        def predictions(alpha):
            definition = define_model(algorithm="TfidfRidge", kwargs={"alpha": alpha})
            return train(self.data, definition, oof_folds=3, **self.params).predictions

        rows = predictions(0.5)
        self.assertEqual(rows["原行号"].to_list(), list(range(1, 7)))
        self.assertEqual(rows["折号"].n_unique(), 3)
        self.assertTrue(rows["预测值"].is_finite().all())
        self.assertFalse(rows["预测值"].equals(predictions(10)["预测值"]))

    def test_text_ridge_uses_automatic_solver_for_sparse_features(self):
        for fit in (define_model, lambda **kw: train(self.data, **self.params, **kw)):
            with self.assertRaises(GmlError) as error:
                fit(algorithm="TfidfRidge", kwargs={"solver": "svd"})
            self.assertEqual(error.exception.field, "kwargs.solver")

    def test_requires_numeric_target_and_regressor(self):
        with self.assertRaises(GmlError) as error:
            train(self.data.with_columns(pl.lit("低价").alias("价格")), **self.params)
        self.assertEqual(error.exception.code, "NON_NUMERIC_TARGET")
        with self.assertRaises(GmlError) as error:
            train(self.data, algorithm="TfidfLogisticRegression", **self.params)
        self.assertEqual(error.exception.code, "ALGORITHM_TASK_MISMATCH")
        self.assertEqual(error.exception.field, "algorithm")
