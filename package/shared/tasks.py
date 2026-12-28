"""让切分、训练和评估使用同一套任务判断。"""

import polars as pl

from ._error.tasks import check_target, check_task


def task_for(y: pl.Series, task: str) -> str:
    """自动判断时把非数值、取值较少的整数标签视为分类。"""
    if task != "quantile":
        check_task(task)
    check_target(y, task)
    if task != "auto":
        return task
    if not y.dtype.is_numeric():
        return "classification"
    few = y.n_unique() <= max(2, min(20, int(len(y) ** 0.5)))
    if few and (y.dtype.is_integer() or (y.cast(pl.Float64) % 1 == 0).all()):
        return "classification"
    return "regression"
