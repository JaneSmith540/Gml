"""把表格的一页样本和整表的列概况交给界面，保留原表供下游计算。"""

from math import isfinite

import polars as pl
import polars.selectors as cs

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


def _counts(frame):
    """只把浮点 NaN 和空值计为缺失，保留日期、文本和无穷值的原有含义。"""
    nulls = frame.null_count().row(0, named=True) if frame.width else {}
    floats = frame.select(cs.float().is_nan().sum())
    nans = floats.row(0, named=True) if floats.width else {}
    return {name: n + nans.get(name, 0) for name, n in nulls.items()}


def _missing_page(frame, counts, offset, limit, fills=None):
    # 按列、再按表内行号分页。同一行的两个缺失单元格各占一项。
    items = []
    ids = getattr(frame, "row_ids", None)
    for name, count in counts.items():
        if offset >= count:
            offset -= count
            continue
        column = frame[name]
        mask = column.is_null()
        if column.dtype.is_float():
            mask |= column.is_nan()
        for index in mask.arg_true().slice(offset, limit - len(items)):
            item = {
                "position": index + 1,
                "column": name,
                "kind": "空值" if column[index] is None else "NaN",
            }
            if ids is not None:
                item["rowId"] = display_value(ids[index])
            if fills is not None:
                item["filled"] = display_value(fills[name])
            items.append(item)
        if len(items) == limit:
            break
        offset = 0
    return {"total": sum(counts.values()), "items": items, "filled": fills is not None}


def preview(
    frame: pl.DataFrame, offset: int = 0, limit: int = 25, *, source=None, fills=None
) -> dict:
    """offset 从 0 开始。统计值覆盖整表，预览只转换当前页的行。"""
    check_integer("offset", offset, "起始行", 0, 2**31 - 1)
    check_integer("limit", limit, "每页行数", 1, 100)

    counts = _counts(frame)
    page = {
        "summary": summary(frame),
        "total": frame.height,
        "columns": frame.columns,
        "fields": frame.columns,
        "stats": [
            {"label": "行数", "value": frame.height},
            {"label": "列数", "value": frame.width},
            {"label": "缺失值", "value": sum(counts.values())},
        ],
        "profiles": [
            {"dtype": str(dtype), "nulls": counts[name]}
            for name, dtype in frame.schema.items()
        ],
        "rows": [
            [display_value(value) for value in row]
            for row in frame.slice(offset, limit).iter_rows()
        ],
    }
    original = frame if source is None else source
    if hasattr(original, "row_ids"):
        page["rowIds"] = [
            display_value(i) for i in original.row_ids.slice(offset, limit)
        ]
    if fills is not None:
        # 只查看实际参与填补的输入列。编码后的列名可能与原列不同。
        counts = _counts(original[list(fills)])
    if any(counts.values()):
        page["missing"] = _missing_page(original, counts, offset, limit, fills)
    return page
