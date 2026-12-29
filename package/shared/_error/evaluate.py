"""核对评估列和任务类型，避免悄悄丢失样本。"""

from contextlib import contextmanager
from math import isfinite

import polars as pl

from ..ml.tasks import (
    MULTI_TARGET_TASKS,
    normalize_quantiles,
    quantile_column,
    task_label,
)
from .base import GmlError
from .prepare import check_indicators, check_labels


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


def evaluation_labels(data, actual, predicted, *, task):
    """沿用模型输出的目标顺序，不从相似的列名猜测目标。"""
    labels = getattr(data, "labels", None)
    name = task_label(task)
    target, single = ("标签", "分类") if task == "multilabel" else ("目标", "回归")
    if labels is None or getattr(data, "task", task) != task:
        raise GmlError(
            "MISSING_LABELS",
            f"找不到{target}信息，请接入{name}模型生成的预测表。",
            port="data",
        )
    check_labels(labels, field="predicted")
    for field, column, default in (
        ("actual", actual, "实际值"),
        ("predicted", predicted, "预测值"),
    ):
        if column != default:
            raise GmlError(
                f"{task.upper()}_COLUMN_OVERRIDE",
                f"{name}同时评估所有{target}，请恢复默认列。只评估一个{target}时，请改选「{single}」并选择对应的两列。",
                field=field,
            )
    return tuple(labels)


def check_table(data, actuals, predictions, *, task):
    if not isinstance(data, pl.DataFrame) or not data.height:
        raise GmlError(
            "EMPTY_EVALUATION", "请接入至少包含一行预测结果的表格。", port="data"
        )
    columns = [("actual", name, "实际值") for name in actuals]
    columns.extend(("predicted", name, "预测值") for name in predictions)
    if "折号" in data.columns:
        columns.append((None, "折号", "折号"))
    for field, name, label in columns:
        if not isinstance(name, str) or name not in data:
            if task == "forecasting" and field == "actual":
                raise GmlError(
                    "MISSING_EVALUATION_COLUMN",
                    f"找不到「{name}」。评估时间序列预测需要实际值，请接入含实际值的验证结果。",
                    port="data",
                    field=field,
                )
            if task in MULTI_TARGET_TASKS:
                raise GmlError(
                    "MISSING_EVALUATION_COLUMN",
                    f"缺少「{name}」。请接入包含每个目标实际值和预测值的验证表。",
                    port="data",
                    field=field,
                )
            if task == "quantile" and field == "predicted":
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
        if (
            task in ("quantile", "multioutput", "forecasting")
            and field is not None
            and not values.dtype.is_numeric()
        ):
            raise GmlError(
                "INVALID_EVALUATION_TYPE",
                f"{task_label(task)}需要数值列。请检查「{name}」的数据类型。",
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
    if task == "multilabel":
        check_indicators(data, [*actuals, *predictions])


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
        if task == "multilabel":
            hint = "请核对每个标签的实际值和预测值，使用 0、1 或布尔值。"
        elif task == "multioutput":
            hint = "请核对各个目标的实际值和预测值，每个目标都要有一对数值列。"
        elif task == "classification":
            hint = "分类时请使用与实际值类型一致的预测类别，概率列请先转为类别。"
        else:
            hint = "回归时请选择两列数值，并检查数值范围。"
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
