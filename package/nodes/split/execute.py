"""先划分行号，再按原来的列顺序提取切片。"""

from dataclasses import dataclass

import polars as pl

from package.shared._error import split as checks
from package.shared._error.node import importing_sklearn
from package.shared.rows import take_rows


@dataclass
class Split:
    first: pl.DataFrame
    second: pl.DataFrame


def _task_for(y: pl.Series, task: str) -> str:
    """自动判断时把非数值、取值较少的整数标签视为分类。"""
    checks.check_target(y, task)
    if task != "auto":
        return task
    if not y.dtype.is_numeric():
        return "classification"
    few = y.n_unique() <= max(2, min(20, int(len(y) ** 0.5)))
    if few and (y.dtype.is_integer() or (y.cast(pl.Float64) % 1 == 0).all()):
        return "classification"
    return "regression"


def _holdout_indices(data, labels, test_size, seed):
    count = checks.holdout_count(data.height, test_size, labels)
    with importing_sklearn():
        import numpy as np
        from sklearn.model_selection import train_test_split

    return train_test_split(
        np.arange(data.height),
        test_size=count,
        random_state=seed,
        stratify=labels.to_numpy() if labels is not None else None,
    )


def _slices(data, indices, columns) -> Split:
    first, second = indices
    return Split(
        take_rows(data, first, columns=columns),
        take_rows(data, second, columns=columns),
    )


def split_table(
    data: pl.DataFrame,
    *,
    method="holdout",
    test_size=0.2,
    seed=42,
    target="",
    task="auto",
    exclude="",
) -> Split:
    """留空目标列即可划分无标签表。分类时按目标列分层抽样。"""
    checks.check_request(data, method, seed, task)
    columns = checks.split_columns(data, target, exclude)
    labels = None
    if target and _task_for(data[target], task) == "classification":
        labels = data[target]
    indices = _holdout_indices(data, labels, test_size, seed)
    return _slices(data, indices, columns)
