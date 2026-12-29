"""把表格的一页样本和整表的列概况交给界面，保留原表供下游计算。"""

from math import isfinite

import polars as pl

from ._error.parameters import check_integer


def summary(frame: pl.DataFrame) -> str:
    return f"{frame.height:,} 行 × {frame.width} 列"


def display_value(value):
    # 浏览器中的 Number 无法精确表示所有 64 位整数。
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        return str(value)
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, bytes):
        return f"二进制数据（{len(value):,} 字节）"
    text = str(value)
    return text if len(text) <= 2048 else text[:2047] + "…"


def preview(frame: pl.DataFrame, offset: int = 0, limit: int = 25) -> dict:
    """offset 从 0 开始。统计值覆盖整表，预览只转换当前页的行。"""
    check_integer("offset", offset, "起始行", 0, 2**31 - 1)
    check_integer("limit", limit, "每页行数", 1, 100)

    nulls = frame.null_count().row(0) if frame.width else ()
    return {
        "summary": summary(frame),
        "total": frame.height,
        "columns": frame.columns,
        "fields": frame.columns,
        "stats": [
            {"label": "行数", "value": frame.height},
            {"label": "列数", "value": frame.width},
            {"label": "缺失值", "value": sum(nulls)},
        ],
        "profiles": [
            {"dtype": str(dtype), "nulls": count}
            for dtype, count in zip(frame.dtypes, nulls, strict=True)
        ],
        "rows": [
            [display_value(value) for value in row]
            for row in frame.slice(offset, limit).iter_rows()
        ],
    }
