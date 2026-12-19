"""检查切分参数，给出能直接调整的列名、比例和行数。"""

from math import ceil

import polars as pl

from .base import GmlError
from .parameters import check_integer


def check_request(data, method, seed, task):
    if not isinstance(data, pl.DataFrame) or data.height < 2:
        raise GmlError("INSUFFICIENT_ROWS", "请接入至少有两行数据的表格。", port="data")
    if method not in ("holdout", "kfold", "time_rolling_window"):
        raise GmlError(
            "UNKNOWN_SPLIT_METHOD",
            "划分方式请选择 holdout、kfold 或 time_rolling_window。",
            field="method",
        )
    check_integer("seed", seed, "随机种子", 0, 2**32 - 1)
    if task not in ("auto", "classification", "regression"):
        raise GmlError("INVALID_TASK", "请选择自动判断、分类或回归。", field="task")


def split_columns(data, target, exclude):
    if not isinstance(target, str) or (target and target not in data.columns):
        raise GmlError(
            "INVALID_TARGET_COLUMN",
            "请选择表格中已有的目标列，或留空以随机划分。",
            field="target",
        )
    if not isinstance(exclude, str):
        raise GmlError("INVALID_EXCLUDE", "请用逗号分隔要移除的列名。", field="exclude")
    ignored = {
        name.strip() for name in exclude.replace("，", ",").split(",") if name.strip()
    }
    if target in ignored:
        raise GmlError(
            "EXCLUDED_TARGET",
            f"请从移除的列中去掉目标列「{target}」。",
            field="exclude",
        )
    missing = sorted(ignored.difference(data.columns))
    if missing:
        raise GmlError(
            "MISSING_COLUMNS",
            f"表格中找不到列「{'」、「'.join(missing)}」。请核对要移除的列名。",
            field="exclude",
            details={"missing": missing},
        )
    columns = [name for name in data.columns if name not in ignored]
    if not columns:
        raise GmlError(
            "NO_COLUMNS", "两张切片至少要保留一列。请减少移除的列。", field="exclude"
        )
    return columns


def check_target(y: pl.Series, task: str):
    if y.dtype.is_nested() or y.dtype in (pl.Object, pl.Binary):
        raise GmlError(
            "INVALID_TARGET_TYPE", "请选择数字、文本或类别作为目标列。", field="target"
        )
    if y.null_count() or (y.dtype.is_float() and not y.is_finite().all()):
        raise GmlError(
            "INVALID_TARGET_VALUES",
            f"目标列「{y.name}」有缺失值或无穷值，请先清理或将目标列留空。",
            field="target",
        )
    if task == "regression" and not y.dtype.is_numeric():
        raise GmlError(
            "NON_NUMERIC_TARGET",
            "回归需要数值目标。请改选数值列或使用分类。",
            field="task",
        )


def holdout_count(height, test_size, labels):
    if type(test_size) not in (float, int) or not 0 < test_size < 1:
        raise GmlError(
            "INVALID_TEST_SIZE",
            "切片二的比例需要大于 0 且小于 1，例如 0.2。",
            field="test_size",
        )
    count = min(height - 1, ceil(height * test_size))
    if labels is not None:
        counts = labels.alias("类别").value_counts()["count"]
        if counts.min() < 2:
            raise GmlError(
                "TOO_FEW_PER_CLASS",
                "分层划分要求每类至少有两行。请补充样本，或将目标列留空以随机划分。",
                field="target",
            )
        if len(counts) > min(count, height - count):
            raise GmlError(
                "SLICE_TOO_SMALL",
                f"目标列有 {len(counts)} 类，每张切片至少需要 {len(counts)} 行。请调整切片二的比例，或将目标列留空。",
                field="test_size",
                details={
                    "classes": len(counts),
                    "firstRows": height - count,
                    "secondRows": count,
                },
            )
    return count
