"""先划分行号，再按原来的列顺序提取切片。"""

from dataclasses import dataclass, field

import polars as pl

from package.shared._error import split as checks
from package.shared._error.node import importing_sklearn
from package.shared._error.parameters import check_integer
from package.shared.folds import FoldPlan, FoldSource, make_folds
from package.shared.rows import take_rows
from package.shared.tasks import task_for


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
            self.first.target,
            self.first.task,
            fold,
            self.fold_plan,
        )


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


def _slices(data, indices, columns, target, task, fold=1, plan=None) -> Split:
    first, second = (take_rows(data, ids, columns=columns) for ids in indices)
    for frame in (first, second):
        frame.target = target
        frame.task = task
    if plan is not None:
        first.fold_source = second.fold_source = FoldSource(data, plan, fold)
        first.fold_side, second.fold_side = "first", "second"
    return Split(
        first,
        second,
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
        and task_for(data[target], task) == "classification"
    ):
        labels = data[target]
    if method == "holdout":
        return _slices(
            data, _holdout_indices(data, labels, test_size, seed), columns, target, task
        )
    plan = make_folds(
        data.height,
        method=method,
        folds=folds,
        seed=seed,
        stratify=labels.to_numpy() if labels is not None else None,
    )
    return _slices(data.clone(), plan.indices(fold), columns, target, task, fold, plan)
