"""时间序列要求每组都有可延续的固定时间间隔。"""

from contextlib import contextmanager
from datetime import date

import polars as pl

from .base import GmlError
from .parameters import check_integer


MAX_ROWS = 1_000_000
INTERVALS = (None, "80%", "90%", "95%")
_RESERVED = {"原行号", "实际值", "预测值", "折号"}


def check_forecast_options(algorithm, kwargs):
    if algorithm not in (
        "NaiveForecaster",
        "SeasonalNaiveForecaster",
        "DriftForecaster",
    ):
        raise GmlError(
            "INVALID_ALGORITHM", "请选择时间序列预测算法。", field="algorithm"
        )
    if not isinstance(kwargs, dict) or not all(isinstance(key, str) for key in kwargs):
        raise GmlError(
            "INVALID_MODEL_OPTIONS", "请将模型参数写成 JSON 对象。", field="kwargs"
        )
    for name, value in kwargs.items():
        if name == "interval":
            if value not in INTERVALS:
                raise GmlError(
                    "INVALID_FORECAST_INTERVAL",
                    "预测区间可选 80%、90% 或 95%。不需要时请选择「不指定」。",
                    field="kwargs.interval",
                )
            continue
        if name != "period" or algorithm != "SeasonalNaiveForecaster":
            raise GmlError(
                "UNKNOWN_MODEL_ARGUMENT",
                f"「{algorithm}」不支持参数「{name}」。",
                field=f"kwargs.{name}",
            )
        check_integer("kwargs.period", value, "季节周期", 1, MAX_ROWS)


def check_columns(
    frame, target, time_column, series_column, covariate_column="", *, future_port=None
):
    future = future_port is not None
    if not isinstance(frame, pl.DataFrame) or not frame.height:
        raise GmlError("EXPECTED_TABLE", "请接入至少有一行的时间序列表。", port="data")
    names = set()
    for field, name, label in (
        ("target", target, "目标列"),
        ("time_column", time_column, "时间列"),
        ("series_column", series_column, "序列标识列"),
        ("covariate_column", covariate_column, "已知协变量列"),
    ):
        if field in ("series_column", "covariate_column") and name == "":
            continue
        if (
            not isinstance(name, str)
            or not name
            or (name not in frame and not (future and field == "target"))
        ):
            raise GmlError(
                "MISSING_FORECAST_COLUMN",
                f"未来表缺少{label}「{name}」。请检查输入列名。"
                if future
                else f"请从数据表中选择一列作为{label}。",
                field=field if not future else None,
                port=future_port,
            )
        if name in names:
            raise GmlError(
                "DUPLICATE_FORECAST_COLUMN",
                "时间列、目标列、序列标识列和已知协变量列不能重复。",
                field=field,
            )
        if field != "target" and name in _RESERVED:
            raise GmlError(
                "FORECAST_COLUMN_CONFLICT",
                f"「{name}」与预测结果列重名。请先用「选列与改名」修改列名。",
                field=field,
            )
        names.add(name)
    if series_column:
        series = frame[series_column]
        if series.null_count() or not (
            series.dtype.is_integer()
            or series.dtype in (pl.String, pl.Categorical, pl.Enum)
        ):
            raise GmlError(
                "INVALID_SERIES_COLUMN",
                f"「{series_column}」须为整数或文本，不能有缺失值。",
                port="data",
            )

    if covariate_column and not _finite_numeric(frame[covariate_column]):
        raise GmlError(
            "INVALID_FORECAST_COVARIATE",
            f"已知协变量列「{covariate_column}」须为数值，不能有缺失值、无穷值或 NaN。",
            field=None if future else "covariate_column",
            port=future_port,
        )


def require_future(covariate_column):
    raise GmlError(
        "MISSING_FUTURE_COVARIATE",
        f"预测需要未来的「{covariate_column}」。请把含该列的未来表接到「验证数据」，或将训练好的模型接到「预测新数据」。",
        port="other",
    )


def _finite_numeric(col):
    return (
        col.dtype.is_numeric()
        and not col.null_count()
        and (not col.dtype.is_float() or col.is_finite().all())
    )


def check_target(col):
    if not _finite_numeric(col):
        raise GmlError(
            "INVALID_FORECAST_TARGET",
            f"目标列「{col.name}」须为数值，不能有缺失值、无穷值或 NaN。",
            port="data",
        )


def check_size(rows):
    if rows > MAX_ROWS:
        raise GmlError(
            "FORECAST_TOO_LARGE",
            "预测表超过 100 万行。请减少预测步数或序列数量。",
            field="horizon",
        )


def check_id(future, name, time_column, series_column):
    if not isinstance(name, str) or (
        name and (not isinstance(future, pl.DataFrame) or name not in future)
    ):
        raise GmlError(
            "INVALID_ID_COLUMN", "请选择未来表中的编号列，或留空。", field="id_column"
        )
    if name and name in (time_column, series_column, "实际值", "预测值", "折号"):
        raise GmlError(
            "ID_COLUMN_CONFLICT",
            f"编号列「{name}」与预测结果列重名。请更换编号列或使用原行号。",
            field="id_column",
        )


def invalid_time(name):
    raise GmlError(
        "INVALID_FORECAST_TIME",
        f"「{name}」须为整数、日期、日期时间或 YYYY-MM-DD 格式的日期文本，不能有缺失值。",
        port="data",
    )


def check_interval(series, interval, step):
    if interval <= 0 or (step is not None and interval != step):
        raise GmlError(
            "IRREGULAR_TIME",
            f"{_series(series)}的时间须按固定间隔递增。请按时间升序排列，检查重复或缺失的时间点。",
            port="data",
        )


def _series(series):
    return f"序列「{series}」" if series is not None else "这条序列"


def check_history(series, count, period):
    if count < 2:
        raise GmlError(
            "INSUFFICIENT_HISTORY",
            f"{_series(series)}至少需要两条历史记录才能确定时间间隔。",
            port="data",
        )
    if count < period:
        raise GmlError(
            "INSUFFICIENT_SEASON",
            f"{_series(series)}只有 {count} 条记录。请至少提供一个完整周期的历史，或减小季节周期。",
            field="kwargs.period",
        )


def check_interval_history(series, count, required):
    if count < required:
        raise GmlError(
            "INSUFFICIENT_INTERVAL_HISTORY",
            f"{_series(series)}只有 {count} 条记录，估计预测区间至少需要 {required} 条。请补充历史或关闭预测区间。",
            field="kwargs.interval",
        )


def check_interval_columns(names, time_column, series_column, id_column=""):
    for field, column in (
        ("time_column", time_column),
        ("series_column", series_column),
        ("id_column", id_column),
    ):
        if column in names:
            raise GmlError(
                "FORECAST_COLUMN_CONFLICT",
                f"「{column}」与预测区间列重名。请更换列名。",
                field=field,
            )


def check_future(series, state, step, horizon, time):
    if state is None:
        raise GmlError(
            "UNKNOWN_SERIES",
            f"训练表中没有{_series(series)}。请核对序列标识。",
            port="data",
        )
    if step > horizon:
        raise GmlError(
            "FORECAST_HORIZON_EXCEEDED",
            f"{_series(series)}超过 {horizon} 个预测步。请增大训练时的预测步数，或减少未来表行数。",
            port="data",
        )
    if time != state.last_time + state.interval * step:
        raise GmlError(
            "INVALID_FUTURE_TIME",
            f"{_series(series)}的未来时间须紧接历史末尾，按原间隔连续递增。请核对时间列和数据划分。",
            port="data",
        )


@contextmanager
def forecasting():
    try:
        yield
    except GmlError:
        raise
    except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise GmlError(
            "FORECAST_RANGE",
            "无法生成预测表。请检查时间、目标值或预测步数是否超出可表示的范围。",
            port="data",
        ) from exc


def check_calendar(ticks, dtype):
    # 表格预览和日期文本都需要四位年份。先在整数刻度上检查外推是否越界。
    units = 1
    if isinstance(dtype, pl.Datetime):
        units = 86400 * {"ms": 10**3, "us": 10**6, "ns": 10**9}[dtype.time_unit]
    epoch = date(1970, 1, 1).toordinal()
    if (
        ticks.min() // units + epoch < 1
        or ticks.max() // units + epoch > date.max.toordinal()
    ):
        raise GmlError(
            "FORECAST_DATE_RANGE",
            "历史和预测日期的年份必须在 0001 到 9999 之间。请检查时间间隔或缩短预测步数。",
            port="data",
        )


def check_time_type(history, future):
    if (
        history == future
        or (history.is_integer() and future.is_integer())
        or (history in (pl.String, pl.Date) and future in (pl.String, pl.Date))
    ):
        return
    raise GmlError(
        "FORECAST_TIME_MISMATCH",
        "未来表的时间列需要与训练表使用相同的时间类型和单位。",
        port="data",
    )


def check_predictions(values):
    if not values.is_finite().all():
        raise GmlError(
            "FORECAST_OVERFLOW",
            "预测值超出数值范围。请减小目标值的量级或缩短预测步数。",
            port="data",
        )
