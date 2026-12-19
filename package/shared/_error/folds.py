"""检查折数、滚动窗口和分层所需的类别数量。"""

from contextlib import contextmanager

from .base import GmlError
from .parameters import check_integer


def check_plan(n_rows, method, folds, seed):
    if not isinstance(method, str) or method not in ("kfold", "time_rolling_window"):
        raise GmlError(
            "INVALID_FOLD_METHOD", "请选择 K 折或时间滚动窗口。", field="method"
        )
    check_integer("folds", folds, "折数", 2, 1000)
    check_integer("seed", seed, "随机种子", 0, 2**32 - 1)
    rolling = method == "time_rolling_window"
    required = folds + 1 if rolling else folds
    if type(n_rows) is not int or n_rows < required:
        reason = "时间滚动窗口要预留初始训练行，" if rolling else ""
        raise GmlError(
            "TOO_FEW_ROWS_FOR_FOLDS",
            f"{reason}{folds} 折至少需要 {required} 行数据。请减少折数或增加样本。",
            field="folds",
            details={"minimumRows": required},
        )


def check_labels(labels, n_rows):
    if labels.shape != (n_rows,):
        raise GmlError(
            "INVALID_STRATIFY_SHAPE",
            f"请为 {n_rows} 行数据各提供一个类别。",
            field="target",
        )
    if labels.dtype.kind in "fc":
        import numpy as np

        if not np.isfinite(labels).all():
            raise GmlError(
                "INVALID_STRATIFY_LABELS",
                "请先处理目标列中的缺失值和无穷值。",
                field="target",
            )


@contextmanager
def encoding_labels():
    try:
        yield
    except GmlError:
        raise
    except (TypeError, ValueError) as exc:
        raise GmlError(
            "INVALID_STRATIFY_LABELS",
            "无法识别类别。请检查目标列的取值类型是否一致。",
            field="target",
        ) from exc


def check_class_count(smallest, folds):
    if smallest < folds:
        raise GmlError(
            "TOO_FEW_ROWS_PER_CLASS",
            f"最少的类别只有 {smallest} 行，无法分成 {folds} 折。请减少折数或清空目标列，改用不分层的 K 折。",
            field="folds",
            details={"smallestClass": smallest, "folds": folds},
        )
