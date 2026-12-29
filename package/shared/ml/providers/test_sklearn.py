"""核对 sklearn 的模型发现、任务能力和搜索信息。"""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

from package.shared.estimators import Estimator, estimators as legacy_estimators

from .sklearn import estimators


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class SklearnProviderTests(unittest.TestCase):
    def test_catalog_preserves_model_names_and_declares_tasks(self):
        models = estimators()
        self.assertIs(legacy_estimators(), models)
        forest = models["RandomForestClassifier"]
        self.assertIsInstance(forest, Estimator)
        self.assertEqual(forest.provider, "sklearn")
        self.assertEqual(forest.modalities, ("tabular",))
        self.assertEqual(forest.tasks, ("binary", "multiclass", "multilabel"))
        self.assertEqual(forest.group, "集成学习")
        self.assertEqual(forest.label, "随机森林分类")
        self.assertIn("rf", forest.aliases)
        self.assertEqual(models["RidgeCV"].label, "岭回归（交叉验证）")
        self.assertEqual(models["QuantileRegressor"].tasks, ("regression", "quantile"))

    def test_multioutput_regressors_predict_single_and_multiple_rows(self):
        import polars as pl
        from sklearn.datasets import make_regression
        from sklearn.utils import get_tags

        from package.nodes.infer.execute import infer_table
        from package.shared.ml.registry import models_for
        from package.shared.preprocessing import prepare
        from package.shared.training import train

        x, y = make_regression(n_samples=40, n_features=5, n_targets=3, random_state=42)
        frame = pl.DataFrame(x, orient="row").hstack(
            pl.DataFrame(y, schema=["甲", "乙", "丙"], orient="row")
        )
        prep = prepare(frame.head(35), frame.tail(1), target=["乙", "丙", "甲"])
        models = models_for(("tabular",), task="multioutput")
        self.assertTrue(
            {
                "LinearRegression",
                "Ridge",
                "RandomForestRegressor",
                "KNeighborsRegressor",
            }
            <= models.keys()
        )
        self.assertNotIn("SVR", models)
        self.assertIn("多目标回归", models["OrthogonalMatchingPursuit"].requirement)
        self.assertIn("n_components", models["PLSRegression"].requirement)
        for name, spec in models.items():
            with self.subTest(algorithm=name):
                self.assertTrue(get_tags(spec.cls()).target_tags.multi_output)
                kwargs = {"radius": 10} if name == "RadiusNeighborsRegressor" else {}
                run = train(prep, task="multioutput", algorithm=name, kwargs=kwargs)
                self.assertEqual(run.predictions.shape, (1, 7))
                table = infer_table(frame.tail(4).drop(*prep.target), run.fitted)
                self.assertEqual(table.shape, (4, 4))
                self.assertEqual(table.labels, tuple(prep.target))

    def test_multitask_regressors_require_multiple_targets_and_refit(self):
        import polars as pl

        from package.shared._error import GmlError
        from package.shared.ml.registry import models_for
        from package.shared.training import train

        rows = pl.DataFrame(
            {"特征": range(30), "甲": range(10, 40), "乙": range(60, 90)}
        )
        multiple = models_for(("tabular",), task="multioutput")
        single = models_for(("tabular",), task="regression")
        for name in (
            "MultiTaskElasticNet",
            "MultiTaskElasticNetCV",
            "MultiTaskLasso",
            "MultiTaskLassoCV",
        ):
            with self.subTest(algorithm=name):
                self.assertNotIn(name, single)
                self.assertEqual(multiple[name].tasks, ("multioutput",))
                params = {"cv": 2} if name.endswith("CV") else {"alpha": 0.1}
                run = train(
                    rows,
                    target=["乙", "甲"],
                    task="multioutput",
                    algorithm=name,
                    kwargs=params,
                    oof_folds=3,
                )
                self.assertEqual(run.predictions.labels, ("乙", "甲"))
                self.assertEqual(run.predictions["折号"].n_unique(), 3)
                self.assertTrue(run.predictions["预测_甲"].is_finite().all())
                with self.assertRaisesRegex(GmlError, "不适用"):
                    train(rows, task="regression", target="甲", algorithm=name)

    def test_quantile_refit_clones_each_level_and_keeps_its_parameters(self):
        import numpy as np
        import polars as pl
        from sklearn.linear_model import QuantileRegressor

        from package.shared.training import train

        rows = pl.DataFrame({"x": range(12), "target": [i**2 for i in range(12)]})
        levels = [0.9, 0.1]
        full = train(rows, task="quantile", kwargs={"quantile": levels, "alpha": 0.1})
        fold = full.refit(rows.head(8), rows.tail(4))
        self.assertEqual(fold.model.quantiles, tuple(levels))
        for previous, current in zip(full.model.models, fold.model.models, strict=True):
            self.assertIsNot(previous, current)
            self.assertEqual(previous.get_params(), current.get_params())

        # 用同一折的处理规则逐个拟合，核对列的顺序和数值。
        actual = fold.fitted.predict(rows.tail(4))
        for index, level in enumerate(levels):
            expected = QuantileRegressor(quantile=level, alpha=0.1).fit(
                fold.prepared.train.to_numpy(), rows["target"].head(8).to_numpy()
            )
            np.testing.assert_allclose(
                actual[:, index], expected.predict(fold.prepared.valid.to_numpy())
            )

    def test_regular_regression_still_uses_a_single_quantile_regressor(self):
        import polars as pl
        from sklearn.linear_model import QuantileRegressor

        from package.shared._error import GmlError
        from package.shared.training import train

        rows = pl.DataFrame({"x": range(10), "target": range(10)})
        for task in ("regression", "auto"):
            options = {"task": task, "algorithm": "QuantileRegressor"}
            result = train(rows, **options, kwargs={"quantile": 0.9})
            self.assertIsInstance(result.model, QuantileRegressor)
            self.assertEqual((result.task, result.model.quantile), ("regression", 0.9))
            with self.assertRaisesRegex(GmlError, "分位数回归") as caught:
                train(rows, **options, kwargs={"quantile": [0.1, 0.9]})
            self.assertEqual(caught.exception.field, "kwargs.quantile")
        with self.assertRaisesRegex(GmlError, "分类.*分位数回归") as caught:
            train(rows.head(2), algorithm="QuantileRegressor")
        self.assertEqual(caught.exception.code, "ALGORITHM_TASK_MISMATCH")

    def test_binary_only_classifier_respects_sklearn_tags(self):
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.utils import get_tags

        tags = get_tags(DecisionTreeClassifier())
        tags.classifier_tags.multi_class = False
        tags.classifier_tags.multi_label = False
        with (
            patch("sklearn.utils.get_tags", return_value=tags),
            patch(
                "sklearn.utils.discovery.all_estimators",
                return_value=[("DecisionTreeClassifier", DecisionTreeClassifier)],
            ),
        ):
            # 使用独立扫描，不改动其他测试读取的缓存。
            models = estimators.__wrapped__()
        self.assertEqual(models["DecisionTreeClassifier"].tasks, ("binary",))
