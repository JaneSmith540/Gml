"""划分和训练共用的分折计划。每行只记录一个验证折号。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from package.shared._error import folds as checks
from package.shared._error.node import importing_sklearn
from package.shared._error.parameters import check_integer

if TYPE_CHECKING:
    from numpy import ndarray


@dataclass(frozen=True, eq=False)
class FoldSource:
    """同一折的两个出口共享这一份来源，供逐折训练时识别。"""

    data: pl.DataFrame
    plan: "FoldPlan"
    current: int


def _window(n_rows, folds):
    # 余数留给初始训练窗口，后续每次向前移动一个验证窗口。
    step = n_rows // (folds + 1)
    return n_rows - folds * step, step


@dataclass(frozen=True, eq=False)
class FoldPlan:
    method: str
    folds: int
    membership: "ndarray"

    def indices(self, fold: int):
        """折号从 1 开始，返回两组从 0 开始的行下标。"""
        check_integer("fold", fold, "当前折", 1, self.folds)
        with importing_sklearn():
            import numpy as np

        if self.method == "time_rolling_window":
            width, step = _window(len(self.membership), self.folds)
            start = (fold - 1) * step
            stop = start + width
            return np.arange(start, stop), np.arange(stop, stop + step)
        valid = self.membership == fold
        return np.flatnonzero(~valid), np.flatnonzero(valid)


def make_folds(n_rows, *, method, folds, seed, stratify=None) -> FoldPlan:
    """K 折可按类别分层。时间窗口只看行序，折号 0 表示该行不参与验证。"""
    checks.check_plan(n_rows, method, folds, seed)
    with importing_sklearn():
        import numpy as np
        from sklearn.model_selection import KFold, StratifiedKFold

    membership = np.zeros(n_rows, dtype=np.uint16)
    if method == "time_rolling_window":
        width, step = _window(n_rows, folds)
        membership[width:] = np.repeat(np.arange(1, folds + 1, dtype=np.uint16), step)
    else:
        options = dict(n_splits=folds, shuffle=True, random_state=seed)
        if stratify is None:
            pairs = KFold(**options).split(range(n_rows))
        else:
            with checks.encoding_labels():
                labels = np.asarray(stratify)
                checks.check_labels(labels, n_rows)
                _, codes, counts = np.unique(
                    labels, return_inverse=True, return_counts=True
                )
            checks.check_class_count(int(counts.min()), folds)
            pairs = StratifiedKFold(**options).split(range(n_rows), codes)
        for number, (_, valid) in enumerate(pairs, start=1):
            membership[valid] = number

    membership.setflags(write=False)
    return FoldPlan(method, folds, membership)
