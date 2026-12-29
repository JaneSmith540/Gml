"""对照每列独立拟合的结果，检查多标签分类的预测顺序和错误定位。"""

from importlib.util import find_spec
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.infer.execute import infer_table
from package.nodes.predict.execute import predict_table
from package.shared._error import GmlError
from package.shared.preprocessing import prepare

from .execute import fit_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class MultilabelTrainTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {"x": range(12), "甲": [1, 0, 0] * 4, "乙": [False, True] * 6}
        )
        self.labels = ["乙", "甲"]

    def test_linear_matches_separate_classifiers_and_keeps_model_parameters(self):
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        model = define_model(algorithm="linear", kwargs={"C": 0.2}, seed=3)
        features = prepare(self.data.head(8), self.data.tail(4), target=self.labels)
        run = fit_table(features, model, task="multilabel")
        self.assertNotIn("predictions", vars(run))
        self.assertEqual(preview(run)["target"], self.labels)
        self.assertEqual(run.fitted.preprocessor.columns, ["x"])
        self.assertEqual(run.model.estimator.max_iter, 1000)
        self.assertEqual(run.model.estimator.random_state, 3)
        table = run.predictions
        self.assertIs(predict_table(table), table)
        self.assertEqual(table.labels, tuple(self.labels))
        for name in self.labels:
            expected = LogisticRegression(C=0.2, max_iter=1000, random_state=3).fit(
                features.train.to_numpy(), features.data[name].to_numpy()
            )
            x = features.valid.to_numpy()
            self.assertEqual(
                table[f"实际_{name}"].to_list(), features.other[name].to_list()
            )
            self.assertEqual(
                table[f"预测_{name}"].to_list(), expected.predict(x).tolist()
            )
            np.testing.assert_allclose(
                table[f"概率_{name}"], expected.predict_proba(x)[:, 1]
            )

    def test_trees_handle_constant_labels_in_each_fold_and_preserve_literal_names(self):
        # 星号和正则表达式在此都是原始列名。
        data = self.data.with_columns(pl.lit(0).alias("*"), pl.lit(1).alias("^x$"))
        for name, kwargs in (
            ("tree", {}),
            ("ExtraTreeClassifier", {}),
            ("forest", {"n_estimators": 3}),
            ("ExtraTreesClassifier", {"n_estimators": 3}),
        ):
            with self.subTest(model=name):
                run = fit_table(
                    data,
                    task="multilabel",
                    target=["^x$", "*", "甲", "乙"],
                    algorithm=name,
                    kwargs=kwargs,
                    oof_folds=3,
                )
                table = run.predictions
                self.assertEqual(table.labels, ("^x$", "*", "甲", "乙"))
                self.assertEqual(table["原行号"].to_list(), list(range(1, 13)))
                self.assertEqual(table["折号"].n_unique(), 3)
                self.assertEqual(table["概率_^x$"].to_list(), [1.0] * 12)
                self.assertEqual(table["概率_*"].to_list(), [0.0] * 12)

    def test_validation_requires_all_or_none_of_the_labels(self):
        new = pl.DataFrame({"x": [8, 9], "编号": ["甲一", "乙二"]})
        run = fit_table(prepare(self.data, new, target=self.labels), task="multilabel")
        self.assertEqual(
            run.predictions.columns,
            ["原行号", "预测_乙", "预测_甲", "概率_乙", "概率_甲"],
        )
        for column in ("预测_乙", "概率_甲", "实际_甲"):
            with self.subTest(column=column), self.assertRaisesRegex(GmlError, "重名"):
                infer_table(new.rename({"编号": column}), run.fitted, id_column=column)
        partial = new.with_columns(pl.lit(1).alias("甲"))
        invalid = partial.with_columns(pl.lit(2).alias("乙"))
        for other in (partial, invalid):
            with (
                self.subTest(columns=other.columns),
                self.assertRaisesRegex(GmlError, "乙"),
            ):
                run.refit(self.data, other).predictions

    def test_requires_explicit_task_binary_labels_and_a_compatible_model(self):
        features = prepare(self.data, target=self.labels)
        for task in ("auto", "classification", "regression"):
            with (
                self.subTest(task=task),
                self.assertRaisesRegex(GmlError, "多标签分类"),
            ):
                fit_table(features, task=task)
        for target in ([], ["甲", "乙"]):
            with (
                self.subTest(target=target),
                self.assertRaisesRegex(GmlError, "处理特征"),
            ):
                fit_table(features, target=target, task="multilabel")
        with self.assertRaisesRegex(GmlError, "至少两个"):
            fit_table(self.data, task="multilabel", target="甲")
        for value in (None, 0.1, float("nan"), "1"):
            data = self.data.with_columns(pl.lit(value).alias("甲"))
            with self.subTest(value=value), self.assertRaisesRegex(GmlError, "甲"):
                fit_table(data, task="multilabel", target=self.labels)
        with self.assertRaisesRegex(GmlError, "多标签分类") as error:
            fit_table(features, define_model(algorithm="SVC"), task="multilabel")
        self.assertEqual(error.exception.port, "definition")
