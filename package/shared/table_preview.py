"""把表格的一页样本和整表的列概况交给界面，保留原表供下游计算。"""

from math import isfinite

import polars as pl


def summary(frame: pl.DataFrame) -> str:
    return f"{frame.height:,} 行 × {frame.width} 列"


def _cell(value):
    # 浏览器中的 Number 无法精确表示所有 64 位整数。
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        return str(value)
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if value is None or isinstance(value, (int, float)):
        return value
    text = str(value)
    return text if len(text) <= 2048 else text[:2047] + "…"


def preview(frame: pl.DataFrame, offset: int = 0, limit: int = 25) -> dict:
    """offset 从 0 开始。统计值覆盖整表，预览只转换当前页的行。"""
    if type(offset) is not int or not 0 <= offset <= 2**31 - 1:
        raise ValueError("起始行需要 0 到 2147483647 之间的整数")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("每页需要 1 到 100 行")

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
            [_cell(value) for value in row]
            for row in frame.slice(offset, limit).iter_rows()
        ],
    }
