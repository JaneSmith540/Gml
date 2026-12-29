"""预测只能使用该序列的历史，时间刻度和每行的身份在输出中保留。"""

from datetime import date
from math import sqrt
import pickle
import unittest

import polars as pl

from ._error import GmlError
from .forecasting import fit_forecast
from .rows import take_rows


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.frame = pl.DataFrame(
            {
                "店": ["甲", "乙"] * 3,
                "日": [1, 5, 3, 6, 5, 7],
                "量": [5, 50, 7, 63, 11, 40],
            }
        )

    def fit(self, **params):
        options = {
            "target": "量",
            "time_column": "日",
            "series_column": "店",
            "horizon": 3,
        }
        return fit_forecast(self.frame, **(options | params))

    def test_interleaved_series_have_independent_cycles_and_trends(self):
        for algorithm, kwargs, expected in (
            ("NaiveForecaster", {}, [11, 11, 11, 40, 40, 40]),
            ("DriftForecaster", {}, [14, 17, 20, 35, 30, 25]),
            ("SeasonalNaiveForecaster", {"period": 2}, [7, 11, 7, 63, 40, 63]),
        ):
            with self.subTest(algorithm=algorithm):
                fit = self.fit(algorithm=algorithm, kwargs=kwargs)
                model = pickle.loads(pickle.dumps(fit))
                self.assertEqual(model.train_rows, 6)
                result = model.forecast()
                self.assertEqual(result.columns, ["店", "日", "预测值"])
                self.assertEqual(result["店"].to_list(), ["甲"] * 3 + ["乙"] * 3)
                self.assertEqual(result["日"].to_list(), [7, 9, 11, 8, 9, 10])
                self.assertEqual(result["预测值"].to_list(), expected)
                self.assertEqual(
                    (result.time_column, result.series_column), ("日", "店")
                )
                self.assertEqual(result.task, "forecasting")

    def test_forecast_intervals_follow_each_series_and_horizon(self):
        # 甲店相邻变化为 2 和 4，跨两步变化为 6。乙店恒定，区间宽度应为零。
        self.frame = self.frame.with_columns(量=pl.Series([5, 50, 7, 50, 11, 50]))
        for algorithm, options, level, z, variances in (
            ("NaiveForecaster", {}, "80%", 1.281551566, [10, 20, 30]),
            ("DriftForecaster", {}, "90%", 1.644853627, [3, 8, 15]),
            (
                "SeasonalNaiveForecaster",
                {"period": 2},
                "95%",
                1.959963985,
                [36, 36, 72],
            ),
        ):
            with self.subTest(algorithm=algorithm):
                plain = self.fit(algorithm=algorithm, kwargs=options).forecast()
                model = self.fit(
                    algorithm=algorithm, kwargs={**options, "interval": level}
                )
                result = model.forecast()
                self.assertTrue(result.select(plain.columns).equals(plain))
                lower, upper = f"预测下限_{level}", f"预测上限_{level}"
                self.assertEqual(result.columns, [*plain.columns, lower, upper])
                for i, variance in enumerate(variances + [0, 0, 0]):
                    point = result["预测值"][i]
                    width = z * sqrt(variance)
                    self.assertAlmostEqual(result[lower][i], point - width)
                    self.assertAlmostEqual(result[upper][i], point + width)

    def test_interval_requires_history_beyond_the_point_forecast(self):
        self.frame = self.frame.head(4)
        for algorithm, options in (
            ("DriftForecaster", {}),
            ("SeasonalNaiveForecaster", {"period": 2}),
        ):
            with self.subTest(algorithm=algorithm):
                model = self.fit(
                    algorithm=algorithm, kwargs={**options, "interval": None}
                )
                self.assertEqual(model.forecast().columns, ["店", "日", "预测值"])
                with self.assertRaises(GmlError) as caught:
                    self.fit(algorithm=algorithm, kwargs={**options, "interval": "90%"})
                self.assertEqual(caught.exception.code, "INSUFFICIENT_INTERVAL_HISTORY")
                self.assertEqual(caught.exception.field, "kwargs.interval")

    def test_future_rows_keep_input_order_and_never_feed_actuals_to_model(self):
        model = self.fit(algorithm="DriftForecaster")
        source = pl.DataFrame(
            {
                "店": ["甲", "乙", "乙"],
                "日": [7, 8, 9],
                "量": [100, 200, 300],
                "编号": ["a", "b", "c"],
            }
        )
        future = take_rows(source, [1, 0, 2], columns=source.columns)
        self.assertEqual(
            model.forecast(future, validation=True).rows(),
            [(2, "乙", 8, 200, 35), (1, "甲", 7, 100, 14), (3, "乙", 9, 300, 30)],
        )
        new = source.drop("量").head(1)
        self.assertEqual(
            model.forecast(new, id_column="编号").rows(), [("a", "甲", 7, 14)]
        )
        self.assertNotIn("实际值", model.forecast(future))
        self.assertEqual(model.forecast(new).rows(), [(1, "甲", 7, 14)])

    def test_calendar_and_timestamp_precision(self):
        for times, expected in (
            (["2024-02-27", "2024-02-28"], ["2024-02-29", "2024-03-01"]),
            (
                [date(2024, 2, 27), date(2024, 2, 28)],
                [date(2024, 2, 29), date(2024, 3, 1)],
            ),
        ):
            model = fit_forecast(
                pl.DataFrame({"日期": times, "销量": [12, 13]}),
                time_column="日期",
                target="销量",
                horizon=2,
            )
            self.assertEqual(model.forecast()["日期"].to_list(), expected)
        times = pl.Series([101, 103]).cast(pl.Datetime("ns"))
        model = fit_forecast(
            pl.DataFrame({"时间": times, "量": [1, 3]}), target="量", time_column="时间"
        )
        self.assertEqual(model.forecast()["时间"].to_physical().to_list(), [105])

    def test_date_and_forecast_value_must_remain_representable(self):
        late = pl.DataFrame({"日": ["9999-12-30", "9999-12-31"], "量": [1, 2]})
        model = fit_forecast(late, time_column="日", target="量")
        with self.assertRaisesRegex(GmlError, "9999"):
            model.forecast()
        extreme = pl.DataFrame({"日": [1, 2], "量": [-1e308, 1e308]})
        model = fit_forecast(
            extreme, time_column="日", target="量", algorithm="DriftForecaster"
        )
        with self.assertRaisesRegex(GmlError, "数值范围"):
            model.forecast()

    def test_invalid_columns_history_and_parameters(self):
        for params, field in (
            ({"target": ["量", "日"]}, "target"),
            ({"series_column": "量"}, "series_column"),
            ({"time_column": ""}, "time_column"),
            ({"horizon": True}, "horizon"),
            ({"horizon": 600_000}, "horizon"),
            ({"algorithm": "LinearRegression"}, "algorithm"),
            ({"kwargs": {"period": 1}}, "kwargs.period"),
            ({"kwargs": {"interval": "100%"}}, "kwargs.interval"),
            ({"kwargs": {"interval": 0.9}}, "kwargs.interval"),
            ({"algorithm": "SeasonalNaiveForecaster"}, "kwargs.period"),
            (
                {"algorithm": "SeasonalNaiveForecaster", "kwargs": {"period": 0}},
                "kwargs.period",
            ),
        ):
            with self.subTest(params=params), self.assertRaises(GmlError) as caught:
                self.fit(**params)
            self.assertEqual(caught.exception.field, field)
        for times in (
            [1],
            [1, 1],
            [2, 1],
            [1, 2, 4],
            [1, None],
            [1.0, 2.0],
            ["2023-02-28", "2023-02-29"],
            ["2024-1-01", "2024-1-02"],
        ):
            with self.subTest(times=times), self.assertRaises(GmlError):
                fit_forecast(
                    pl.DataFrame({"日": times, "量": [2] * len(times)}),
                    time_column="日",
                    target="量",
                )
        for invalid in (None, True, "1", float("inf"), float("nan")):
            with self.subTest(value=invalid), self.assertRaisesRegex(GmlError, "量"):
                fit_forecast(
                    self.frame.with_columns(pl.lit(invalid).alias("量")),
                    time_column="日",
                    target="量",
                    series_column="店",
                )

    def test_reject_unmatched_or_overlapping_future(self):
        model = self.fit(horizon=2)
        for group, times in (
            ("新店", [7]),
            ("甲", [5]),
            ("甲", [9]),
            ("甲", [7, 7]),
            ("甲", [7, 9, 11]),
        ):
            with self.subTest(group=group, times=times), self.assertRaises(GmlError):
                model.forecast(pl.DataFrame({"店": [group] * len(times), "日": times}))
        missing = pl.DataFrame({"日": [7]})
        with self.assertRaisesRegex(GmlError, "序列标识列"):
            model.forecast(missing)
        future = missing.with_columns(店=pl.lit("甲"), 量=pl.lit("未知"))
        with self.assertRaisesRegex(GmlError, "量"):
            model.forecast(future, validation=True)
        with self.assertRaisesRegex(GmlError, "重名"):
            model.forecast(future, id_column="店")
