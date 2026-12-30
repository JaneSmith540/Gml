"""检查监督学习任务与标签。"""

import polars as pl

from ..ml.tasks import EXECUTION_LABELS
from .base import GmlError


def check_task(task):
    if task not in ("auto", *EXECUTION_LABELS):
        raise GmlError("INVALID_TASK", "请选择自动判断、分类或回归。", field="task")


def check_target(y: pl.Series, task: str):
    if y.dtype.is_nested() or y.dtype in (pl.Object, pl.Binary):
        raise GmlError(
            "INVALID_TARGET_TYPE", "请选择数字、文本或类别作为目标列。", field="target"
        )
    if y.null_count() or (y.dtype.is_float() and not y.is_finite().all()):
        raise GmlError(
            "INVALID_TARGET_VALUES",
            f"目标列「{y.name}」有缺失值或无穷值，请先填补或移除这些行。",
            field="target",
        )
    if task in ("regression", "quantile") and not y.dtype.is_numeric():
        raise GmlError(
            "NON_NUMERIC_TARGET",
            "回归需要数值目标。请改选数值列或使用分类。",
            field="task",
        )


def check_metric_task(task, supported):
    if task not in supported:
        raise GmlError("INVALID_TASK", f"暂不支持评估任务「{task}」。", field="task")


def check_unique_model(name, provider, models):
    if name in models:
        raise GmlError(
            "DUPLICATE_MODEL",
            f"模型库「{provider}」重复注册了模型「{name}」。请检查模型标识。",
            field="algorithm",
        )


def check_modalities(modalities, supported, required):
    if (
        not isinstance(modalities, (tuple, list))
        or not modalities
        or not all(isinstance(item, str) for item in modalities)
        or len(set(modalities)) != len(modalities)
    ):
        raise GmlError(
            "INVALID_MODALITIES",
            "请用非空列表指定输入模态，每种模态只选一次。",
            field="modalities",
        )
    for inputs in supported:
        if set(inputs) == set(modalities) and (not required or inputs == required):
            return inputs
    raise GmlError(
        "UNSUPPORTED_MODALITIES",
        "所选任务不支持这组输入模态。请更改任务或重新选择输入模态。",
        field="modalities",
    )
