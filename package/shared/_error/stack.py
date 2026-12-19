"""检查按行追加的输入，指出两张表中不同的列。"""

from contextlib import contextmanager

import polars as pl

from .base import GmlError


def _check_columns(left, right):
    left_names, right_names = set(left), set(right)
    if left_names == right_names:
        return
    left_only = [name for name in left if name not in right_names]
    right_only = [name for name in right if name not in left_names]
    differences = []
    if left_only:
        differences.append(f"第一张表独有「{'」、「'.join(left_only)}」")
    if right_only:
        differences.append(f"第二张表独有「{'」、「'.join(right_only)}」")
    raise GmlError(
        "COLUMN_MISMATCH",
        "，".join(differences)
        + "。请核对列名，或开启「保留不同的列」并将缺少的值留空。",
        field="allow_missing",
        details={"leftOnly": left_only, "rightOnly": right_only},
    )


@contextmanager
def stacking(left, right, allow_missing):
    for port, label, frame in (
        ("left", "第一张表", left),
        ("right", "第二张表", right),
    ):
        if not isinstance(frame, pl.DataFrame):
            raise GmlError("EXPECTED_TABLE", f"请在「{label}」接入数据表。", port=port)
    if not isinstance(allow_missing, bool):
        raise GmlError(
            "INVALID_BOOLEAN",
            "请将「保留不同的列」设为开启或关闭。",
            field="allow_missing",
        )
    if not allow_missing:
        _check_columns(left.columns, right.columns)
    try:
        yield
    except pl.exceptions.PolarsError as exc:
        raise GmlError(
            "INCOMPATIBLE_COLUMNS",
            "无法按行追加。请将两张表中的同名列转换为兼容的数据类型。",
        ) from exc
