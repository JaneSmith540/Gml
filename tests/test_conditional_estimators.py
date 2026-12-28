"""训练和复用有输入限制的模型时，检查实际送入模型的数据。"""

from importlib.util import find_spec
import math
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import polars as pl

from package.nodes.define.definition import algorithm_field
from package.nodes.define.execute import define_model
from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.ml import registry
from package.shared.preprocessing import prepare
from package.shared.training import Fitted, train


_BAYES = ("MultinomialNB", "ComplementNB")


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class ConditionalEstimatorTests(unittest.TestCase):
    def test_catalog_describes_the_requirements_of_each_model(self):
        field = algorithm_field()
        models = field["estimators"]
        for name, label, requirement in (
            ("MultinomialNB", "多项式朴素贝叶斯", "非负"),
            ("ComplementNB", "补集朴素贝叶斯", "非负"),
            ("GammaRegressor", "伽马回归", "大于 0"),
            ("PoissonRegressor", "泊松回归", "至少有一个正数"),
        ):
            with self.subTest(algorithm=name):
                self.assertEqual(field["optionLabels"][name], label)
                self.assertIn(requirement, models[name]["requirement"])
                self.assertIn("alpha", models[name]["fields"])
        self.assertFalse(models["Ridge"].get("requirement"))
        self.assertNotIn("CategoricalNB", models)

    def test_bayes_checks_processed_features_and_accepts_unscaled_counts(self):
        rows = pl.DataFrame(
            {"词甲": [2, 0] * 6, "词乙": [0, 2] * 6, "target": [0, 1] * 6}
        )
        counts = prepare(rows, standardize=False)
        for name in _BAYES:
            with self.subTest(algorithm=name):
                definition = define_model(algorithm=name, kwargs={"alpha": 0.5})
                # 原表没有负值，默认标准化后出现负值。
                with self.assertRaises(GmlError) as caught:
                    train(rows, definition, task="classification")
                error = caught.exception
                self.assertEqual(
                    (error.code, error.port), ("NEGATIVE_FEATURES", "data")
                )
                self.assertIn("处理特征", error.message)
                self.assertIn("标准化", error.message)
                result = train(counts, definition, task="classification", oof_folds=3)
                self.assertEqual(result.model.alpha, 0.5)
                report = evaluate_table(result.predictions)
                self.assertEqual(report.folds.height, 3)
                self.assertEqual(report.metrics["accuracy"], 1)
                self.assertIn("概率_1", result.predictions.columns)

    def test_bayes_rechecks_transformed_features_after_reloading(self):
        rows = pl.DataFrame({"次数": [2, 3, 4, 5], "target": [0, 0, 1, 1]})
        features = prepare(rows, minmax=True)
        # 新表的数值低于训练最小值，按原规则缩放后才会变成负数。
        new = pl.DataFrame({"次数": [1]})
        for name in _BAYES:
            with self.subTest(algorithm=name), TemporaryDirectory() as folder:
                fitted = train(features, algorithm=name, task="classification").fitted
                model = load_model(save_model(fitted, directory=folder))
                self.assertEqual(list(model.predict(rows)), list(fitted.predict(rows)))
                for predict in (model.predict, lambda data: infer_table(data, model)):
                    with self.assertRaisesRegex(GmlError, "非负") as caught:
                        predict(new)
                    error = caught.exception
                    self.assertEqual(
                        (error.code, error.port), ("NEGATIVE_FEATURES", "data")
                    )

    def test_another_registration_of_the_same_model_keeps_its_input_requirements(self):
        spec = registry.models_for(("tabular",))["MultinomialNB"]
        providers = {"sklearn": ("scikit-learn", lambda: {"WordCounts": spec})}
        rows = pl.DataFrame({"次数": [2, 3, 4, 5], "target": [0, 0, 1, 1]})
        with patch.object(registry, "PROVIDERS", providers):
            result = train(
                prepare(rows, standardize=False),
                algorithm="WordCounts",
                task="classification",
            )
        self.assertEqual(result.fitted.model_id, "WordCounts")
        with self.assertRaises(GmlError) as caught:
            result.fitted.predict(pl.DataFrame({"次数": [-1]}))
        self.assertEqual(caught.exception.code, "NEGATIVE_FEATURES")

    def test_regressors_predict_and_score_positive_values_with_negative_features(self):
        for name, start in (("GammaRegressor", 1), ("PoissonRegressor", 0)):
            with self.subTest(algorithm=name):
                rows = pl.DataFrame(
                    {"特征": range(-6, 6), "target": range(start, start + 12)}
                )
                result = train(rows, algorithm=name, task="regression", oof_folds=2)
                report = evaluate_table(result.predictions)
                self.assertEqual(report.task, "regression")
                self.assertEqual(report.folds.height, 2)
                self.assertTrue(math.isfinite(report.metrics["rmse"]))
                self.assertGreater(result.predictions["预测值"].min(), 0)

    def test_regressor_target_errors_point_to_the_target_column(self):
        for name, target, code, hint in (
            ("GammaRegressor", [0, 1, 2], "NON_POSITIVE_TARGET", "大于 0"),
            ("GammaRegressor", [-1, 1, 2], "NON_POSITIVE_TARGET", "大于 0"),
            ("PoissonRegressor", [-1, 1, 2], "INVALID_POISSON_TARGET", "非负"),
            ("PoissonRegressor", [0, 0, 0], "INVALID_POISSON_TARGET", "至少有一个正数"),
        ):
            with self.subTest(algorithm=name, target=target):
                rows = pl.DataFrame({"特征": [1, 2, 3], "销量": target})
                with self.assertRaisesRegex(GmlError, hint) as caught:
                    train(rows, target="销量", task="regression", algorithm=name)
                self.assertEqual(
                    (caught.exception.code, caught.exception.field), (code, "target")
                )

    def test_each_fold_checks_training_targets_and_validation_features(self):
        # 唯一的正数被留作验证时，泊松回归的训练目标全为零。
        sales = pl.DataFrame({"特征": range(8), "target": [1] + [0] * 7})
        poisson = train(
            sales, task="regression", algorithm="PoissonRegressor", oof_folds=2
        )
        # 唯一的最小值被留作验证时，该折的缩放结果包含负数。
        rows = pl.DataFrame({"次数": range(1, 9), "target": [0, 1] * 4})
        bayes = train(
            prepare(rows, minmax=True),
            task="classification",
            algorithm="MultinomialNB",
            oof_folds=2,
        )
        for result, code in (
            (poisson, "INVALID_POISSON_TARGET"),
            (bayes, "NEGATIVE_FEATURES"),
        ):
            with self.subTest(algorithm=result.model_id):
                with self.assertRaises(GmlError) as caught:
                    _ = result.predictions
                self.assertEqual(caught.exception.code, code)
                self.assertIn(caught.exception.details["fold"], (1, 2))

    def test_legacy_model_without_registration_still_accepts_negative_values(self):
        rows = pl.DataFrame({"特征": [-2, -1, 0, 1], "target": [-3, -2, -1, 0]})
        fitted = train(rows, task="regression", algorithm="Ridge").fitted
        legacy = Fitted(fitted.model, fitted.task, fitted.preprocessor)
        new = pl.DataFrame({"特征": [-4]})
        self.assertEqual(list(legacy.predict(new)), list(fitted.predict(new)))
        self.assertLess(infer_table(new, legacy)["预测值"][0], 0)
