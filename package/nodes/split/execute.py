"""先划分行号，再按原来的列顺序提取切片。"""

from dataclasses import dataclass, field

import polars as pl

from package.shared._error import split as checks
from package.shared._error.node import importing_sklearn
from package.shared._error.parameters import check_integer
from package.shared.rows import take_rows

from .folds import FoldPlan, make_folds


@dataclass(eq=False)
class Split:
    first: pl.DataFrame
    second: pl.DataFrame
    fold: int = 1
    fold_plan: FoldPlan | None = field(default=None, repr=False)
    _source: pl.DataFrame | None = field(default=None, repr=False)

    @property
    def folds(self) -> int:
        return self.fold_plan.folds if self.fold_plan else 1

    def for_fold(self, fold: int) -> "Split":
        """复用本次分折结果，按需取出另一折的两张表。"""
        check_integer("fold", fold, "当前折", 1, self.folds)
        if fold == self.fold or self.fold_plan is None:
            return self
        return _slices(
            self._source,
            self.fold_plan.indices(fold),
            self.first.columns,
            fold,
            self.fold_plan,
        )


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


def _slices(data, indices, columns, fold=1, plan=None) -> Split:
    first, second = indices
    return Split(
        take_rows(data, first, columns=columns),
        take_rows(data, second, columns=columns),
        fold=fold,
        fold_plan=plan,
        _source=data if plan is not None else None,
    )


def split_table(
    data: pl.DataFrame,
    *,
    method="holdout",
    folds=5,
    fold=1,
    test_size=0.2,
    seed=42,
    target="",
    task="auto",
    exclude="",
) -> Split:
    """比例和 K 折可按类别分层。时间窗口只使用当前行序。"""
    checks.check_request(data, method, seed, task)
    columns = checks.split_columns(data, target, exclude)
    labels = None
    if (
        method != "time_rolling_window"
        and target
        and _task_for(data[target], task) == "classification"
    ):
        labels = data[target]
    if method == "holdout":
        return _slices(data, _holdout_indices(data, labels, test_size, seed), columns)
    plan = make_folds(
        data.height,
        method=method,
        folds=folds,
        seed=seed,
        stratify=labels.to_numpy() if labels is not None else None,
    )
    return _slices(data.clone(), plan.indices(fold), columns, fold, plan)
