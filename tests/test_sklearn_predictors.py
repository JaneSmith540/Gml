"""逐类核对本机 sklearn 的分类器和回归器，并在 GML 中训练和预测。"""

from importlib.util import find_spec
import unittest
import warnings

import polars as pl

from package.nodes.infer.execute import infer_table
from package.shared.ml.providers.sklearn import estimators
from package.shared.preprocessing import prepare
from package.shared.training import train


def _examples():
    import numpy as np

    # 非负整数也能作为类别编号。给回归目标添加少量噪声，避免完全线性相关。
    rng = np.random.default_rng(4)
    x = rng.integers(0, 4, (70, 5))
    features = pl.DataFrame(x, orient="row")
    binary = (x[:, 0] + x[:, 2]) % 2
    partial = binary.copy()
    partial[-2:] = -1
    numeric = x[:, 0] + x[:, 1] + 1 + rng.uniform(0, 0.1, len(x))

    def example(first, second=None, *, single_feature=False):
        inputs = features[:, :1] if single_feature else features
        table = inputs.with_columns(pl.Series("甲", first))
        target = "甲"
        if second is not None:
            table = table.with_columns(pl.Series("乙", second))
            target = ["甲", "乙"]
        return prepare(table, target=target, standardize=False), inputs.head(6)

    return {
        "binary": example(binary),
        "semi_supervised": example(partial),
        "multilabel": example(binary, x[:, 1] % 2),
        "regression": example(numeric),
        "multioutput": example(numeric, x[:, 2] + x[:, 3] + 1),
        "IsotonicRegression": example(numeric, single_feature=True),
    }


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class SklearnPredictorTests(unittest.TestCase):
    def test_catalog_matches_each_kind_except_deprecated_estimators(self):
        from sklearn.utils.discovery import all_estimators

        models = estimators()
        for kind, tasks, deprecated in (
            (
                "classifier",
                {"classification", "multilabel"},
                "PassiveAggressiveClassifier",
            ),
            ("regressor", {"regression", "multioutput"}, "PassiveAggressiveRegressor"),
        ):
            with self.subTest(kind=kind):
                available = dict(all_estimators(type_filter=kind))
                available.pop(deprecated, None)
                registered = {
                    name: spec.cls
                    for name, spec in models.items()
                    if spec.task in tasks
                }
                self.assertEqual(registered, available)

    def test_each_estimator_fits_and_predicts_with_default_parameters(self):
        from sklearn.exceptions import ConvergenceWarning
        from threadpoolctl import threadpool_limits

        models = estimators()
        examples = _examples()
        # 小表只检查能否运行，神经网络在默认迭代次数内可能还没收敛。
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
                module=r"sklearn\.linear_model\._logistic",
            )
            for name, spec in models.items():
                with self.subTest(algorithm=name):
                    task = spec.tasks[0]
                    key = (
                        "semi_supervised"
                        if spec.learning_mode == "semi_supervised"
                        else task
                    )
                    if name == "IsotonicRegression":
                        key = name
                    data, inputs = examples[key]
                    result = train(data, algorithm=name, task=task)
                    output = infer_table(inputs, result.fitted)
                    self.assertEqual(output.height, inputs.height)
                    expected = (
                        ["预测_甲", "预测_乙"]
                        if task in {"multilabel", "multioutput"}
                        else ["预测值"]
                    )
                    for column in expected:
                        self.assertTrue(output[column].is_finite().all())
                    for column in output.columns:
                        if column.startswith("概率_"):
                            self.assertTrue(output[column].is_between(0, 1).all())
