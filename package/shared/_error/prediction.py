"""预测新表前核对输入，避免覆盖编号列。"""

from contextlib import contextmanager

import polars as pl

from ..ml.tasks import (
    actual_label_column,
    predicted_label_column,
    probability_label_column,
    quantile_column,
)
from .base import GmlError
from .prepare import check_indicators, check_numeric_targets


def fitted_model(model, *, port):
    from ..training import Fitted, TrainingResult

    if isinstance(model, TrainingResult):
        return model.fitted
    if not isinstance(model, Fitted):
        raise GmlError("EXPECTED_MODEL", "请接入「训练模型」输出的模型。", port=port)
    return model


def check_prediction_table(data):
    if isinstance(data, pl.DataFrame):
        if "预测值" in data.columns:
            return
        labels = getattr(data, "labels", ())
        if labels and all(
            predicted_label_column(name) in data.columns for name in labels
        ):
            return
        levels = getattr(data, "quantiles", ())
        if levels and all(quantile_column(level) in data.columns for level in levels):
            return
    raise GmlError(
        "EXPECTED_PREDICTIONS",
        "请接入训练步骤的预测表。只有模型时，请用「预测新数据」并接入一张表。",
        port="data",
    )


def check_validation(prepared):
    if prepared.other is None:
        raise GmlError(
            "MISSING_VALIDATION",
            "尚未接入验证表。请将第二张切片接到「处理特征」的第二个入口，或使用「预测新数据」。",
            port="data",
        )


def check_validation_labels(other, labels, task):
    """验证表可以不带答案，提供答案时需包含所有目标列。"""
    missing = [name for name in labels if name not in other]
    if len(missing) == len(labels):
        return False
    if missing:
        raise GmlError(
            "MISSING_LABEL_COLUMNS",
            f"验证表缺少目标列「{'」、「'.join(missing)}」。请补齐所有目标列，或使用「预测新数据」。",
            port="data",
            details={"missing": missing},
        )
    if task == "multioutput":
        check_numeric_targets(other, labels)
    else:
        check_indicators(other, labels)
    return True


def check_inputs(data, model, id_column):
    if not isinstance(data, pl.DataFrame) or not data.height:
        raise GmlError(
            "EMPTY_PREDICTION_INPUT", "请接入至少有一行的数据表或切片。", port="data"
        )
    model = fitted_model(model, port="model")
    if not isinstance(id_column, str) or (id_column and id_column not in data.columns):
        raise GmlError(
            "INVALID_ID_COLUMN",
            "请从输入表选择已有的编号列，或留空使用原行号。",
            field="id_column",
        )
    return model


def check_output(rows, classes, id_column, quantiles, targets, *, task):
    size = len(quantiles) or len(classes) or len(targets)
    if size > 2048 or rows * size > 20_000_000:
        if targets:
            raise GmlError(
                f"{task.upper()}_TABLE_TOO_LARGE",
                "预测表过大。请减少目标列，或将数据分批预测。",
                port="data",
                details={"rows": rows, "labels": size},
            )
        if quantiles:
            raise GmlError(
                "QUANTILE_TABLE_TOO_LARGE",
                "分位数预测表过大。请减少分位点，或将数据分批预测。",
                port="data",
                details={"rows": rows, "quantiles": size},
            )
        raise GmlError(
            "PROBABILITY_TABLE_TOO_LARGE",
            "概率表过大。请核对分类目标列，或将数据分批预测。",
            port="data",
            details={"rows": rows, "classes": len(classes)},
        )
    if (
        id_column == "预测值"
        or any(id_column == f"概率_{label}" for label in classes)
        or any(id_column == quantile_column(level) for level in quantiles)
        or any(
            id_column in (actual_label_column(name), predicted_label_column(name))
            for name in targets
        )
        or (
            task == "multilabel"
            and any(id_column == probability_label_column(name) for name in targets)
        )
    ):
        raise GmlError(
            "ID_COLUMN_CONFLICT",
            f"编号列「{id_column}」与预测结果列重名。请更换编号列或使用原行号。",
            field="id_column",
        )


@contextmanager
def predicting():
    try:
        yield
    except GmlError as exc:
        if exc.port == "data":
            raise
        raise GmlError(
            exc.code, exc.message, field=exc.field, port="data", details=exc.details
        ) from exc
    except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise GmlError(
            "PREDICTION_FAILED",
            "无法预测这张表。请检查各特征的值和类型是否符合训练时的要求。",
            port="data",
        ) from exc
