"""训练表格和已处理的特征，核对模型参数、类别与目标。"""

from importlib.util import find_spec
import json
import unittest

import polars as pl

from package.shared._error import GmlError
from package.shared.preprocessing import prepare

from .execute import fit_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class TrainTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {"编号": range(10), "值": range(10), "标签": ["甲", "乙"] * 5}
        )

    def test_model_options_and_labels(self):
        for algorithm, name, options in (
            ("linear", "LogisticRegression", {"C": 0.25}),
            ("tree", "DecisionTreeClassifier", {"min_samples_leaf": 2}),
            ("forest", "RandomForestClassifier", {"n_estimators": 5}),
            (
                "ExtraTreesClassifier",
                "ExtraTreesClassifier",
                {"n_estimators": 5, "max_depth": 2},
            ),
        ):
            with self.subTest(algorithm=algorithm):
                result = fit_table(
                    self.data,
                    target="标签",
                    exclude="编号",
                    algorithm=algorithm,
                    kwargs=options,
                )
                self.assertEqual(result.model.classes_.tolist(), ["乙", "甲"])
                self.assertEqual(result.model.n_features_in_, 1)
                self.assertEqual(result.model.random_state, 42)
                self.assertEqual(preview(result)["model"], name)
                json.dumps(preview(result), allow_nan=False)
                for key, value in options.items():
                    self.assertEqual(result.model.get_params()[key], value)

    def test_regression_uses_the_supplied_features(self):
        raw = pl.DataFrame({"x": range(10), "y": [i * 0.5 for i in range(10)]})
        features = prepare(raw, target="y")
        for algorithm in ("linear", "tree", "forest"):
            result = fit_table(features, algorithm=algorithm)
            self.assertEqual(result.task, "regression")
            self.assertIs(result.prepared, features)
            self.assertIsNot(result.fitted, result)
            self.assertIs(result.fitted.model, result.model)
            self.assertNotIn("y", features.train.columns)
        linear = fit_table(features)
        self.assertAlmostEqual(linear.model.predict(features.train.to_numpy())[3], 1.5)

    def test_actionable_training_errors(self):
        for changes, field in (
            ({"algorithm": "unknown"}, "algorithm"),
            ({"target": ""}, "target"),
            ({"kwargs": {"n_estimators": 3}}, "kwargs.n_estimators"),
            ({"kwargs": {"C": -1}}, "kwargs"),
            (
                {"algorithm": "BaggingClassifier", "kwargs": {"estimator": "tree"}},
                "kwargs.estimator",
            ),
            ({"task": "invalid"}, "task"),
        ):
            with self.subTest(changes=changes), self.assertRaises(GmlError) as caught:
                fit_table(self.data, **({"target": "标签"} | changes))
            self.assertEqual(caught.exception.field, field)
        with self.assertRaisesRegex(GmlError, "一个类别"):
            fit_table(self.data.head(1), target="标签")
        with self.assertRaisesRegex(GmlError, "目标列"):
            fit_table(prepare(self.data, target="标签"), target="值")
