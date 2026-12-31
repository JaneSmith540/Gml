"""训练曲线只读取模型保存的逐轮损失，按实际训练轮次显示。"""

from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import polars as pl

from package.nodes.train.execute import fit_table
from package.runtime.artifacts import load_model, save_model
from package.runtime.preview import preview_result


def details(result):
    return json.loads(json.dumps(preview_result(result)["model"], allow_nan=False))


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class TrainingCurveTests(unittest.TestCase):
    def fit(self, algorithm, **options):
        from sklearn.exceptions import ConvergenceWarning

        classification = algorithm.endswith("Classifier")
        data = pl.DataFrame(
            {"x": range(60), "target": [0, 1] * 30 if classification else range(60)}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return fit_table(
                data,
                task="classification" if classification else "regression",
                algorithm=algorithm,
                kwargs=options,
            )

    def test_mlp_epochs_ignore_validation_scores_and_survive_save(self):
        for algorithm in ("MLPClassifier", "MLPRegressor"):
            with self.subTest(algorithm=algorithm):
                result = self.fit(
                    algorithm, max_iter=4, hidden_layer_sizes=[3], early_stopping=True
                )
                model = result.model
                self.assertEqual(len(model.validation_scores_), 4)
                expected = {
                    "unit": "epoch",
                    "total": 4,
                    "points": [
                        {"step": step, "loss": loss}
                        for step, loss in enumerate(model.loss_curve_, 1)
                    ],
                }
                with (
                    patch.object(model, "fit") as fit,
                    patch.object(model, "predict") as predict,
                ):
                    self.assertEqual(details(result)["trainingCurve"], expected)
                    self.assertEqual(details(result.fitted)["trainingCurve"], expected)
                    fit.assert_not_called()
                    predict.assert_not_called()
                self.assertNotIn("predictions", vars(result))
                with TemporaryDirectory() as folder:
                    restored = load_model(save_model(result.fitted, directory=folder))
                    self.assertEqual(details(restored)["trainingCurve"], expected)

    def test_boosting_iterations_and_internal_validation_loss(self):
        for kind in ("Classifier", "Regressor"):
            with self.subTest(kind=kind):
                result = self.fit("GradientBoosting" + kind, n_estimators=3)
                curve = details(result)["trainingCurve"]
                self.assertEqual(curve["unit"], "iteration")
                self.assertEqual(curve["total"], 3)
                self.assertEqual(
                    curve["points"],
                    [
                        {"step": i, "loss": loss}
                        for i, loss in enumerate(result.model.train_score_, 1)
                    ],
                )
                hist = self.fit(
                    "HistGradientBoosting" + kind,
                    max_iter=3,
                    min_samples_leaf=3,
                    early_stopping=True,
                )
                curve = details(hist)["trainingCurve"]
                self.assertEqual(curve["unit"], "iteration")
                self.assertEqual(curve["total"], 3)
                self.assertEqual(
                    curve["points"],
                    [
                        {
                            "step": i,
                            "loss": -hist.model.train_score_[i],
                            "validationLoss": -hist.model.validation_score_[i],
                        }
                        for i in range(1, 4)
                    ],
                )

    def test_missing_or_invalid_loss_history_is_omitted(self):
        result = self.fit("MLPClassifier", solver="lbfgs", max_iter=3)
        self.assertGreater(result.model.n_iter_, 0)
        self.assertNotIn("trainingCurve", details(result))
        result = self.fit("MLPRegressor", max_iter=2)
        for values in (None, [], [1.0, float("nan")], [float("inf")], [[0.5]]):
            result.model.loss_curve_ = values
            self.assertNotIn("trainingCurve", details(result))
        hist = self.fit("HistGradientBoostingClassifier", early_stopping=False)
        self.assertNotIn("trainingCurve", details(hist))
        scored = self.fit(
            "HistGradientBoostingClassifier",
            max_iter=2,
            early_stopping=True,
            scoring="accuracy",
        )
        self.assertNotIn("trainingCurve", details(scored))

    def test_long_history_preserves_extremes_and_alignment_of_both_series(self):
        result = self.fit(
            "HistGradientBoostingRegressor", max_iter=2, early_stopping=True
        )
        model = result.model
        model.train_score_ = [-2.0] * 2001
        model.validation_score_ = [-3.0] * 2001
        model.train_score_[100], model.train_score_[101] = -9, -1
        model.validation_score_[102], model.validation_score_[103] = -8, -2
        curve = details(result)["trainingCurve"]
        self.assertEqual(curve["total"], 2000)
        steps = [p["step"] for p in curve["points"]]
        self.assertLessEqual(len(steps), 500)
        self.assertEqual(steps, sorted(set(steps)))
        self.assertTrue({1, 100, 101, 102, 103, 2000}.issubset(steps))
        for point in curve["points"]:
            i = point["step"]
            self.assertEqual(point["loss"], -model.train_score_[i])
            self.assertEqual(point["validationLoss"], -model.validation_score_[i])
        # 只要有缺失、无效或错位的验证损失，就只展示完整的训练记录。
        for values in (None, [-2.0] * 2000, [-2.0] * 2000 + [float("nan")]):
            model.validation_score_ = values
            points = details(result)["trainingCurve"]["points"]
            self.assertTrue(all("validationLoss" not in p for p in points))
            self.assertLessEqual(len(points), 500)
