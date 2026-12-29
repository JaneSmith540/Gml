"""单条或多条等间隔序列的点预测，拟合时只保留外推所需的历史值。"""

from dataclasses import dataclass, field
from itertools import repeat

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


def _time_series(name, values, dtype):
    if dtype.is_integer():
        return pl.Series(name, values, dtype=dtype)
    ticks = pl.Series(name, values, dtype=pl.Int64)
    checks.check_calendar(ticks, dtype)
    if dtype in (pl.Date, pl.String):
        dates = ticks.cast(pl.Date)
        return dates.dt.strftime("%Y-%m-%d") if dtype == pl.String else dates
    return ticks.cast(dtype)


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

    def _generated(self):
        times, keys, predictions = [], [], []
        for key, state in self.histories.items():
            for step in range(1, self.horizon + 1):
                times.append(state.last_time + state.interval * step)
                predictions.append(state.predict(step, self.algorithm))
            if self.series_column:
                keys.extend(repeat(key, self.horizon))
        columns = []
        if self.series_column:
            columns.append(pl.Series(self.series_column, keys, dtype=self.series_dtype))
        columns.append(_time_series(self.time_column, times, self.time_dtype))
        return columns, predictions

    def _provided(self, future, id_column, validation):
        checks.check_columns(
            future, self.target, self.time_column, self.series_column, future=True
        )
        checks.check_size(future.height)
        times = future[self.time_column]
        checks.check_time_type(self.time_dtype, times.dtype)
        predictions, steps = [], {}
        for key, time in zip(
            _keys(future, self.series_column), _times(times), strict=True
        ):
            state = self.histories.get(key)
            step = steps[key] = steps.get(key, 0) + 1
            checks.check_future(key, state, step, self.horizon, time)
            predictions.append(state.predict(step, self.algorithm))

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
        return columns, predictions

    def forecast(self, future=None, *, id_column="", validation=False) -> pl.DataFrame:
        """无未来表时按组生成全部步数，提供未来表时只预测所列的后续时间。"""
        checks.check_id(future, id_column, self.time_column, self.series_column)
        with checks.forecasting():
            columns, predictions = (
                self._generated()
                if future is None
                else self._provided(future, id_column, validation)
            )
            values = pl.Series("预测值", predictions, dtype=pl.Float64)
            checks.check_predictions(values)
            result = pl.DataFrame([*columns, values])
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
    horizon=1,
    algorithm="NaiveForecaster",
    kwargs=None,
) -> ForecastModel:
    """每组单独确定时间间隔和末尾值，允许不同序列的记录交错。"""
    kwargs = {} if kwargs is None else kwargs
    checks.check_forecast_options(algorithm, kwargs)
    check_integer("horizon", horizon, "预测步数", 1, checks.MAX_ROWS)
    checks.check_columns(frame, target, time_column, series_column)
    checks.check_target(frame[target])
    period = kwargs.get("period", 7) if algorithm == "SeasonalNaiveForecaster" else 1
    histories = {}
    with checks.forecasting():
        times = _times(frame[time_column])
        values = frame[target].cast(pl.Float64)
        for key, time, value in zip(
            _keys(frame, series_column), times, values, strict=True
        ):
            if key not in histories:
                checks.check_size((len(histories) + 1) * horizon)
                histories[key] = _History(time, value, [value])
            else:
                histories[key].append(key, time, value, period)
    for key, state in histories.items():
        checks.check_history(key, state.count, period)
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
    )
