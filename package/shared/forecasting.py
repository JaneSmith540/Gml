"""为等间隔序列生成点预测和可选的预测区间。"""

from dataclasses import dataclass, field
from itertools import repeat
from math import hypot, sqrt
from statistics import NormalDist

import polars as pl

from ._error import forecasting as checks
from ._error.parameters import check_integer


@dataclass(slots=True)
class _History:
    last_time: int
    first_value: float
    recent: list[float]
    interval: int | None = None
    count: int = 1
    error_norm: float = 0.0

    def observe_error(self, value, period, algorithm):
        """覆盖旧值前，用 hypot 累积该组训练残差的二范数。"""
        if self.count < period:
            return
        previous = self.recent[self.count % period]
        error = value - previous
        if algorithm == "DriftForecaster":
            # 漂移量是相邻变化的均值。按 Welford 递推式扣除均值，不保存差分序列。
            if self.count == 1:
                return
            mean = (previous - self.first_value) / (self.count - 1)
            error = (error - mean) * sqrt((self.count - 1) / self.count)
        self.error_norm = hypot(self.error_norm, error)

    def forecast_std(self, step, period, algorithm):
        if algorithm == "DriftForecaster":
            factor = step * (1 + step / (self.count - 1))
            return self.error_norm * sqrt(factor / (self.count - 2))
        # 末值预测相当于周期为 1 的季节朴素预测。
        cycles = 1 + (step - 1) // period
        return self.error_norm * sqrt(cycles / (self.count - period))

    def append(self, key, time, value, period):
        interval = time - self.last_time
        checks.check_interval(key, interval, self.interval)
        self.last_time, self.interval = time, interval
        # 固定长度的循环缓冲，收到第一个周期后只更新最早的一项。
        if self.count < period:
            self.recent.append(value)
        else:
            self.recent[self.count % period] = value
        self.count += 1

    def predict(self, step, algorithm):
        if algorithm == "DriftForecaster":
            last = self.recent[0]
            return last + (last - self.first_value) / (self.count - 1) * step
        return self.recent[(self.count + step - 1) % len(self.recent)]


def _times(column):
    """用整型刻度计算，避免 Python 日期时间转换丢失纳秒。"""
    if column.null_count():
        checks.invalid_time(column.name)
    if column.dtype.is_integer():
        return column
    if column.dtype == pl.String:
        dates = column.str.to_date("%Y-%m-%d", strict=False)
        if dates.null_count() or not dates.dt.strftime("%Y-%m-%d").equals(column):
            checks.invalid_time(column.name)
        column = dates
    if column.dtype == pl.Date or isinstance(column.dtype, pl.Datetime):
        ticks = column.to_physical()
        checks.check_calendar(ticks, column.dtype)
        return ticks
    checks.invalid_time(column.name)


def _keys(frame, name):
    return frame[name] if name else repeat(None, frame.height)


def _fit_effects(frame, target, series_column, covariate_column):
    """只用本折历史，按组估计协变量每增加一个单位时目标的平均变化。"""
    key = pl.col(series_column) if series_column else pl.lit(None)
    x = pl.col(covariate_column).cast(pl.Float64)
    y = pl.col(target).cast(pl.Float64)
    # 该组历史中协变量没变过时，沿用原预测，不猜测变化幅度。
    variance = x.var(ddof=0)
    slope = pl.when(variance == 0).then(0.0).otherwise(pl.cov(x, y, ddof=0) / variance)
    stats = frame.group_by(key.alias("key")).agg(
        x.mean().alias("center"), slope.alias("slope")
    )
    checks.check_predictions(stats["slope"])
    return {key: (center, slope) for key, center, slope in stats.iter_rows()}


def _covariates(frame, column):
    return frame[column].cast(pl.Float64) if column else repeat(None, frame.height)


def _effect(effects, key, value):
    if effects is None:
        return 0.0
    center, slope = effects[key]
    return slope * (value - center) if slope else 0.0


def _time_series(name, values, dtype):
    if dtype.is_integer():
        return pl.Series(name, values, dtype=dtype)
    ticks = pl.Series(name, values, dtype=pl.Int64)
    checks.check_calendar(ticks, dtype)
    if dtype in (pl.Date, pl.String):
        dates = ticks.cast(pl.Date)
        return dates.dt.strftime("%Y-%m-%d") if dtype == pl.String else dates
    return ticks.cast(dtype)


def _interval_columns(level):
    return f"预测下限_{level}", f"预测上限_{level}"


@dataclass(eq=False)
class ForecastModel:
    algorithm: str
    period: int
    horizon: int
    time_column: str
    series_column: str
    target: str
    train_rows: int
    time_dtype: pl.DataType
    series_dtype: pl.DataType | None
    histories: dict[str | int | None, _History] = field(repr=False)
    covariate_column: str = ""
    effects: dict[str | int | None, tuple[float, float]] | None = field(
        default=None, repr=False
    )
    interval: str | None = None

    def _generated(self):
        if self.covariate_column:
            checks.require_future(self.covariate_column)
        times, keys, predictions, deviations = [], [], [], []
        for key, state in self.histories.items():
            for step in range(1, self.horizon + 1):
                times.append(state.last_time + state.interval * step)
                predictions.append(state.predict(step, self.algorithm))
                if self.interval:
                    deviations.append(
                        state.forecast_std(step, self.period, self.algorithm)
                    )
            if self.series_column:
                keys.extend(repeat(key, self.horizon))
        columns = []
        if self.series_column:
            columns.append(pl.Series(self.series_column, keys, dtype=self.series_dtype))
        columns.append(_time_series(self.time_column, times, self.time_dtype))
        return columns, predictions, deviations

    def _provided(self, future, id_column, validation):
        checks.check_columns(
            future,
            self.target,
            self.time_column,
            self.series_column,
            self.covariate_column,
            future_port="other" if validation else "data",
        )
        checks.check_size(future.height)
        times = future[self.time_column]
        checks.check_time_type(self.time_dtype, times.dtype)
        predictions, steps, deviations = [], {}, []
        for key, time, x in zip(
            _keys(future, self.series_column),
            _times(times),
            _covariates(future, self.covariate_column),
            strict=True,
        ):
            state = self.histories.get(key)
            step = steps[key] = steps.get(key, 0) + 1
            checks.check_future(key, state, step, self.horizon, time)
            predictions.append(
                state.predict(step, self.algorithm) + _effect(self.effects, key, x)
            )
            if self.interval:
                deviations.append(state.forecast_std(step, self.period, self.algorithm))

        if id_column:
            ids = future[id_column]
        elif hasattr(future, "row_ids"):
            ids = future.row_ids.alias("原行号")
        else:
            ids = pl.int_range(1, future.height + 1, eager=True).alias("原行号")
        columns = [ids]
        if self.series_column:
            columns.append(future[self.series_column])
        columns.append(times)
        # 实际值只用于展示和评估，不能参与多步预测。
        if validation and self.target in future:
            checks.check_target(future[self.target])
            columns.append(future[self.target].alias("实际值"))
        return columns, predictions, deviations

    def forecast(self, future=None, *, id_column="", validation=False) -> pl.DataFrame:
        """按组预测未来。使用协变量时，未来表须提供各步已知的值。"""
        checks.check_id(future, id_column, self.time_column, self.series_column)
        with checks.forecasting():
            columns, predictions, deviations = (
                self._generated()
                if future is None
                else self._provided(future, id_column, validation)
            )
            values = pl.Series("预测值", predictions, dtype=pl.Float64)
            checks.check_predictions(values)
            columns.append(values)
            if self.interval:
                names = _interval_columns(self.interval)
                checks.check_interval_columns(
                    names, self.time_column, self.series_column, id_column
                )
                coverage = int(self.interval[:-1]) / 100
                radius = pl.Series(deviations) * NormalDist().inv_cdf(
                    (1 + coverage) / 2
                )
                for name, bound in zip(
                    names, (values - radius, values + radius), strict=True
                ):
                    checks.check_predictions(bound)
                    columns.append(bound.alias(name))
            result = pl.DataFrame(columns)
        result.task = "forecasting"
        result.time_column = self.time_column
        result.series_column = self.series_column
        return result


def fit_forecast(
    frame,
    *,
    target,
    time_column,
    series_column="",
    covariate_column="",
    horizon=1,
    algorithm="NaiveForecaster",
    kwargs=None,
) -> ForecastModel:
    """每组单独确定时间间隔和末尾值，允许不同序列的记录交错。"""
    kwargs = {} if kwargs is None else kwargs
    checks.check_forecast_options(algorithm, kwargs)
    check_integer("horizon", horizon, "预测步数", 1, checks.MAX_ROWS)
    checks.check_columns(frame, target, time_column, series_column, covariate_column)
    checks.check_target(frame[target])
    period = kwargs.get("period", 7) if algorithm == "SeasonalNaiveForecaster" else 1
    interval = kwargs.get("interval")
    if interval:
        checks.check_interval_columns(
            _interval_columns(interval), time_column, series_column
        )
    histories = {}
    with checks.forecasting():
        times = _times(frame[time_column])
        values = frame[target].cast(pl.Float64)
        effects = (
            _fit_effects(frame, target, series_column, covariate_column)
            if covariate_column
            else None
        )
        # 先扣除已知协变量的线性影响，再对剩余序列应用原有算法。
        for key, time, value, x in zip(
            _keys(frame, series_column),
            times,
            values,
            _covariates(frame, covariate_column),
            strict=True,
        ):
            value -= _effect(effects, key, x)
            if key not in histories:
                checks.check_size((len(histories) + 1) * horizon)
                histories[key] = _History(time, value, [value])
            else:
                state = histories[key]
                if interval:
                    state.observe_error(value, period, algorithm)
                state.append(key, time, value, period)
    for key, state in histories.items():
        checks.check_history(key, state.count, period)
        if interval:
            minimum = 3 if algorithm == "DriftForecaster" else period + 1
            checks.check_interval_history(key, state.count, minimum)
    return ForecastModel(
        algorithm,
        period,
        horizon,
        time_column,
        series_column,
        target,
        frame.height,
        frame[time_column].dtype,
        frame[series_column].dtype if series_column else None,
        histories,
        covariate_column,
        effects,
        interval,
    )
