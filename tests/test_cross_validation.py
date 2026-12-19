"""把工作流整表的折外预测与独立逐折拟合的 sklearn 结果对照。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("sklearn") is None:
    raise unittest.SkipTest("未安装 sklearn 可选依赖，跳过逐折预测测试")

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from package.runtime.engine import run


def workflow(source, **params):
    nodes = {
        "raw": source,
        "cut": {"type": "table.Split@1", "inputs": {"data": "raw"}, "params": params},
        "prep": {
            "type": "table.Prepare@1",
            "inputs": {"data": "cut.first", "other": "cut.second"},
        },
        "fit": {
            "type": "table.Fit@1",
            "inputs": {"data": "prep"},
            "params": {"algorithm": "linear"},
        },
        "predict": {"type": "table.Predict@1", "inputs": {"data": "fit.fitted"}},
        "report": {"type": "table.Evaluate@1", "inputs": {"data": "predict"}},
    }
    return {"schemaVersion": 1, "nodes": nodes}


class CrossValidationTests(unittest.TestCase):
    def test_iris_predictions_match_independent_fits_even_when_viewing_fold_three(self):
        graph = workflow(
            {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            method="kfold",
            folds=5,
            fold=3,
            seed=42,
            target="target",
        )
        x, y = load_iris(return_X_y=True)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        probabilities = np.empty((len(y), 3))
        folds = np.empty(len(y), dtype=int)
        scores = []
        for i, (train, valid) in enumerate(cv.split(x, y), start=1):
            model = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
            ).fit(x[train], y[train])
            probabilities[valid] = model.predict_proba(x[valid])
            folds[valid] = i
            scores.append(model.score(x[valid], y[valid]))

        table = run(graph, target="fit.predictions")
        self.assertTrue(table.equals(run(graph, target="predict")))
        np.testing.assert_array_equal(table["原行号"], np.arange(1, len(y) + 1))
        np.testing.assert_array_equal(table["实际值"], y)
        np.testing.assert_array_equal(table["折号"], folds)
        predicted = probabilities.argmax(axis=1)
        np.testing.assert_array_equal(table["预测值"], predicted)
        values = table[["概率_0", "概率_1", "概率_2"]].to_numpy()
        np.testing.assert_allclose(values, probabilities, atol=1e-7)
        report = run(graph, target="report")
        self.assertAlmostEqual(report.metrics["accuracy"], (y == predicted).mean())
        np.testing.assert_array_equal(report.folds["折号"], np.arange(1, 6))
        np.testing.assert_allclose(report.folds["accuracy"], scores)

    def test_rolling_predictions_only_use_previous_five_rows(self):
        graph = workflow(
            {"type": "dataset.File@1", "params": {"file": "时序.csv"}},
            method="time_rolling_window",
            folds=3,
            target="金额",
            task="regression",
        )
        x = np.arange(1, 12).reshape(-1, 1)
        y = x[:, 0] ** 2
        with TemporaryDirectory() as folder:
            rows = "".join(f"{t},{t**2}\n" for t in range(1, 12))
            (Path(folder) / "时序.csv").write_text(
                "时刻,金额\n" + rows, encoding="utf-8"
            )
            table = run(graph, target="fit.predictions", directory=folder)

        expected = []
        for end in (5, 7, 9):
            model = LinearRegression().fit(x[end - 5 : end], y[end - 5 : end])
            expected.extend(model.predict(x[end : end + 2]))
        np.testing.assert_array_equal(table["原行号"], np.arange(6, 12))
        np.testing.assert_array_equal(table["折号"], [1, 1, 2, 2, 3, 3])
        np.testing.assert_array_equal(table["实际值"], y[5:])
        np.testing.assert_allclose(table["预测值"], expected)
