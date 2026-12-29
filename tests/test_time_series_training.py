"""从历史表拟合、验证和复用时间序列模型。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.infer.execute import infer_table
from package.nodes.split.execute import split_table
from package.runtime.artifacts import load_model, save_model
from package.runtime.engine import WorkflowSession
from package.runtime.objects import ObjectStore
from package.runtime.preview import preview_result
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError
from package.shared.preprocessing import prepare
from package.shared.training import train

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ForecastTrainingTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.history = pl.DataFrame({"日": [1, 2, 3], "量": [3, 7, 9]})
        self.params = dict(task="forecasting", target="量", time_column="日", horizon=2)

    def test_default_model_and_signed_object_round_trip(self):
        result = train(self.history, **self.params)
        self.assertEqual((result.model_id, result.provider), ("NaiveForecaster", "gml"))
        self.assertNotIn("predictions", vars(result))
        self.assertIn("预测 2 步", preview_result(result)["summary"])
        graph = {"nodes": {"fit": {"type": "table.Fit@1", "params": self.params}}}
        store = ObjectStore(self.home, signing_key=b"x" * 32)
        store.record(graph, {"fit": result})
        [entry] = store.list()
        self.assertEqual(entry["name"], "末值预测")
        recovered = ObjectStore(self.home, signing_key=b"x" * 32).read(
            "model", entry["id"]
        )
        self.assertEqual(preview_result(recovered), preview_result(result))
        self.assertEqual(result.predictions.rows(), [(4, 9.0), (5, 9.0)])
        self.assertEqual(
            infer_table(pl.DataFrame({"日": [4]}), recovered).rows(), [(1, 4, 9.0)]
        )

    def test_known_covariate_is_fitted_per_series_and_never_uses_future_sales(self):
        history = pl.DataFrame(
            {
                "店": ["甲", "乙"] * 4,
                "日": [1, 1, 2, 2, 3, 3, 4, 4],
                "促销": [0, 0, 1, 1, 1, 1, 0, 0],
                "量": [10, 90, 15, 80, 15, 80, 10, 90],
            }
        )
        future = pl.DataFrame(
            {
                "店": ["乙", "甲", "乙", "甲"],
                "日": [5, 5, 6, 6],
                "促销": [1, 1, 0, 0],
                "量": [1, 2, 3, 4],
            }
        )
        for algorithm, kwargs in (
            ("NaiveForecaster", {}),
            ("SeasonalNaiveForecaster", {"period": 2}),
            ("DriftForecaster", {}),
        ):
            with self.subTest(algorithm=algorithm):
                result = train(
                    history,
                    define_model(algorithm=algorithm, kwargs=kwargs),
                    other=future,
                    series_column="店",
                    covariate_column="促销",
                    **self.params,
                )
                self.assertEqual(
                    result.predictions["预测值"].to_list(), [80, 15, 90, 10]
                )
                self.assertEqual(result.predictions["实际值"].to_list(), [1, 2, 3, 4])
                predicted = infer_table(future.drop("量"), result.fitted)
                self.assertTrue(predicted.equals(result.predictions.drop("实际值")))

    def test_covariate_requires_future_values_but_does_not_block_training(self):
        history = self.history.with_columns(pl.lit(0).alias("促销"))
        result = train(history, covariate_column="促销", **self.params)
        with self.assertRaises(GmlError) as error:
            _ = result.predictions
        self.assertEqual(error.exception.code, "MISSING_FUTURE_COVARIATE")
        # 历史中没有促销，未来新增促销时仍沿用末值。
        future = pl.DataFrame({"日": [4], "促销": [1]})
        self.assertEqual(infer_table(future, result.fitted)["预测值"].item(), 9)
        with self.assertRaisesRegex(GmlError, "促销") as missing:
            train(
                history,
                other=future.drop("促销"),
                covariate_column="促销",
                **self.params,
            ).predictions
        self.assertEqual(missing.exception.port, "other")
        for x in (None, "是", float("inf"), float("nan")):
            bad = future.with_columns(pl.lit(x).alias("促销"))
            with self.assertRaisesRegex(GmlError, "促销"):
                infer_table(bad, result.fitted)
        for name in ("量", "日", "缺少的列"):
            with self.assertRaises(GmlError) as error:
                train(history, covariate_column=name, **self.params)
            self.assertEqual(error.exception.field, "covariate_column")

    @unittest.skipUnless(find_spec("sklearn"), "划分和保存需要 sklearn 可选依赖")
    def test_interval_refits_on_each_history_and_survives_save(self):
        # 第一折只有 [10, 10]，第二折只有 [20, 22]。最后两行只用来验证。
        data = pl.DataFrame({"日": range(1, 7), "量": [10, 10, 20, 22, 0, 1000]})
        split = split_table(data, method="time_rolling_window", folds=2)
        definition = define_model(
            algorithm="NaiveForecaster", kwargs={"interval": "90%"}
        )
        result = train(split.first, definition, other=split.second, **self.params)
        rows = result.predictions
        self.assertEqual(rows["预测上限_90%"].head(2).to_list(), [10, 10])
        self.assertAlmostEqual(rows["预测上限_90%"][2], 22 + 2 * 1.644853627)
        self.assertEqual(rows["原行号"].to_list(), [3, 4, 5, 6])
        model = load_model(save_model(result.fitted, directory=self.home))
        future = infer_table(split.second.drop("量"), model)
        self.assertEqual(future["预测下限_90%"].to_list(), [10, 10])

    def test_long_date_series_uses_raw_slices(self):
        # 4500 个日期做独热编码会超过特征表上限。直接验证只需读取两列。
        times = pl.date_range(
            pl.date(2000, 1, 1), pl.date(2024, 12, 31), eager=True
        ).cast(pl.String)
        data = pl.DataFrame({"日": times, "量": range(len(times))})
        result = train(data.head(4500), other=data.slice(4500, 2), **self.params)
        self.assertEqual(result.predictions["预测值"].to_list(), [4499.0, 4499.0])
        self.assertEqual(result.predictions["实际值"].to_list(), [4500, 4501])

    @unittest.skipUnless(find_spec("sklearn"), "处理特征需要 sklearn 可选依赖")
    def test_direct_and_prepared_validation_agree(self):
        valid = pl.DataFrame({"日": [4, 5], "量": [10, 12]})
        raw = prepare(self.history, target="量")
        paired = prepare(self.history, valid, target="量")
        for task in ("regression", "forecasting"):
            params = {**self.params, "task": task}
            expected = train(paired, **params).predictions
            for source in (raw, self.history):
                direct = train(source, other=valid, **params)
                self.assertTrue(direct.predictions.equals(expected))
            with self.assertRaises(GmlError) as error:
                train(paired, other=valid, **params)
            self.assertEqual(error.exception.port, "other")
        self.assertIsNone(raw.other)

    def test_rejects_bad_period_and_incompatible_definition(self):
        with self.assertRaises(GmlError) as error:
            define_model(algorithm="SeasonalNaiveForecaster", kwargs={"period": 0})
        self.assertEqual(error.exception.field, "kwargs.period")
        with self.assertRaises(GmlError) as error:
            train(self.history, define_model(algorithm="forest"), **self.params)
        self.assertEqual(error.exception.port, "definition")
        self.assertEqual(error.exception.code, "ALGORITHM_TASK_MISMATCH")

    @unittest.skipUnless(find_spec("sklearn"), "保存模型需要 sklearn 可选依赖")
    def test_saved_model_ignores_future_target_and_preserves_id(self):
        result = train(self.history, algorithm="DriftForecaster", **self.params)
        folder = save_model(result.fitted, directory=self.home)
        info = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(info["time_column"], "日")
        self.assertEqual(info["horizon"], 2)
        self.assertFalse((folder / "preprocessor.joblib").exists())
        model = load_model(folder)
        future = pl.DataFrame({"单号": ["040", "050"], "日": [4, 5], "量": [-999, 999]})
        self.assertEqual(
            infer_table(future, model, id_column="单号").rows(),
            [("040", 4, 12.0), ("050", 5, 15.0)],
        )
        self.assertEqual(model.predict(future).tolist(), [12.0, 15.0])
        with self.assertRaises(GmlError) as error:
            infer_table(self.history, model)
        self.assertEqual(error.exception.code, "INVALID_FUTURE_TIME")

    @unittest.skipUnless(
        find_spec("sklearn"), "示例中的划分和评估需要 sklearn 可选依赖"
    )
    def test_example_keeps_backtest_separate_from_future_and_reuses_cache(self):
        graph = json.loads(
            (EXAMPLES / "time-series-forecasting.gml.json").read_text(encoding="utf-8")
        )
        graph.pop("layout")
        self.assertEqual(parse_python(generate_python(graph)), graph)
        session = WorkflowSession(directory=EXAMPLES)
        results = session.run_all(graph)
        forecast = results["future"]
        self.assertEqual(forecast.shape, (14, 3))
        self.assertEqual(forecast.row(0), ("东店", "2026-06-29", 45.0))
        self.assertEqual(forecast.row(-1), ("西店", "2026-07-05", 120.0))
        validation = results["backtest"].predictions
        self.assertEqual(validation["原行号"].to_list(), list(range(15, 57)))
        self.assertEqual(validation["折号"].to_list(), [1] * 14 + [2] * 14 + [3] * 14)
        self.assertEqual(
            validation["预测值"].to_list(), results["source"]["销量"].head(42).to_list()
        )
        self.assertEqual(results["report"].metrics["mae"], 2.5)
        self.assertEqual(results["fit"].model.train_rows, 56)
        self.assertEqual(results["backtest"].model.train_rows, 14)
        session.run(graph, target="future")
        self.assertEqual(session.executed, [])
        graph["nodes"]["define"]["params"]["kwargs"]["period"] = 1
        changed = session.run(graph, target="future")
        self.assertEqual(
            set(session.executed), {"define", "fit", "fit.predictions", "future"}
        )
        self.assertEqual(changed["预计销量"].head(7).n_unique(), 1)
