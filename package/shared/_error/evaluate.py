"""核对评估列和任务类型，避免悄悄丢失样本。"""

from contextlib import contextmanager
from math import isfinite

import polars as pl

from ..ml.tasks import normalize_quantiles, quantile_column
from .base import GmlError


def evaluation_quantiles(data, predicted):
    """默认评估全部分位数。手选列只能使用预测表声明的分位数。"""
    levels = getattr(data, "quantiles", None)
    if levels is None:
        raise GmlError(
            "MISSING_QUANTILES",
            "找不到分位数信息，请接入分位数回归模型生成的预测表。",
            port="data",
        )
    levels = normalize_quantiles(levels, field="predicted")
    if predicted == "预测值":
        return levels
    for level in levels:
        if predicted == quantile_column(level):
            return (level,)
    raise GmlError(
        "MISSING_EVALUATION_COLUMN",
        "请从预测表中选择已有的分位数列，或使用默认值评估全部分位数。",
        port="data",
        field="predicted",
    )


def check_table(data, actual, predictions, *, quantile=False):
    if not isinstance(data, pl.DataFrame) or not data.height:
        raise GmlError(
            "EMPTY_EVALUATION", "请接入至少包含一行预测结果的表格。", port="data"
        )
    columns = [("actual", actual, "实际值")]
    columns.extend(("predicted", name, "预测值") for name in predictions)
    if "折号" in data.columns:
        columns.append((None, "折号", "折号"))
    for field, name, label in columns:
        if not isinstance(name, str) or name not in data.columns:
            if quantile and field == "predicted":
                raise GmlError(
                    "MISSING_EVALUATION_COLUMN",
                    f"找不到分位数预测列「{name}」。请检查预测表或选择已有的分位数列。",
                    port="data",
                    field=field,
                )
            raise GmlError(
                "MISSING_EVALUATION_COLUMN",
                f"找不到{label}列，请从表头选择对应的列。",
                port="data",
                field=field,
            )
        values = data[name]
        if quantile and field is not None and not values.dtype.is_numeric():
            raise GmlError(
                "INVALID_EVALUATION_TYPE",
                f"分位数回归需要数值列。请检查「{name}」的数据类型。",
                port="data",
                field=field,
            )
        if values.dtype.is_nested() or values.dtype in (pl.Binary, pl.Object):
            raise GmlError(
                "INVALID_EVALUATION_TYPE",
                f"「{name}」需要单个数值或类别。请更换{label}列。",
                port="data",
                field=field,
            )
        if values.null_count() or (
            values.dtype.is_float() and not values.is_finite().all()
        ):
            raise GmlError(
                "INVALID_EVALUATION_VALUES",
                f"「{name}」含有缺失值或无穷值。请先处理这些行再评估。",
                port="data",
                field=field,
            )


@contextmanager
def scoring(task):
    import numpy as np

    try:
        with np.errstate(over="raise", invalid="raise"):
            yield
    except GmlError:
        raise
    except ArithmeticError as exc:
        raise GmlError(
            "NONFINITE_SCORE",
            "指标超出数值范围，请检查实际值和预测值的单位及大小。",
            port="data",
        ) from exc
    except (TypeError, ValueError, pl.exceptions.PolarsError) as exc:
        hint = (
            "分类时请使用与实际值类型一致的预测类别，概率列请先转为类别。"
            if task == "classification"
            else "回归时请选择两列数值，并检查数值范围。"
        )
        raise GmlError(
            "INCOMPATIBLE_SCORES", hint, port="data", field="predicted"
        ) from exc


def check_scores(values):
    if any(v is not None and not isfinite(v) for v in values.values()):
        raise GmlError(
            "NONFINITE_SCORE",
            "指标超出数值范围，请检查实际值和预测值的单位及大小。",
            port="data",
        )
