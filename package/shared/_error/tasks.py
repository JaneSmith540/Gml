"""检查监督学习任务与标签。"""

import polars as pl

from .base import GmlError


def check_task(task):
    if task not in ("auto", "classification", "regression"):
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
    if task == "regression" and not y.dtype.is_numeric():
        raise GmlError(
            "NON_NUMERIC_TARGET",
            "回归需要数值目标。请改选数值列或使用分类。",
            field="task",
        )
