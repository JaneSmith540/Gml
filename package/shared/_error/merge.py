"""合并前检查表的形状和行号，给出可以改用的对齐方式。"""

import polars as pl

from .base import GmlError
from .node import require_multiple


def check_tables(tables, align):
    require_multiple("tables", tables, 2)
    if align not in ("auto", "inner", "position"):
        raise GmlError(
            "INVALID_ALIGNMENT",
            "请按原行号自动对齐、取交集或按行位置合并。",
            field="align",
        )
    for index, table in enumerate(tables, 1):
        if not isinstance(table, pl.DataFrame) or not table.width:
            raise GmlError(
                "EXPECTED_TABLE",
                f"请在第 {index} 个输入接入至少有一列的数据表。",
                port="tables",
                details={"index": index - 1},
            )
    if align != "inner" and any(t.height != tables[0].height for t in tables):
        shapes = [t.shape for t in tables]
        summary = "、".join(
            f"第 {i} 张表 {rows} 行 × {cols} 列"
            for i, (rows, cols) in enumerate(shapes[:5], 1)
        )
        raise GmlError(
            "ROW_COUNT_MISMATCH",
            f"各表行数不同，{summary}。列数可以不同。请核对输入或按原行号取交集。",
            port="tables",
            details={"shapes": shapes},
        )


def check_ids(ids, index):
    if (
        ids.dtype.is_nested()
        or ids.dtype in (pl.Object, pl.Binary)
        or ids.null_count()
        or (ids.dtype.is_float() and not ids.is_finite().all())
        or (ids.dtype == pl.String and ids.str.strip_chars().eq("").any())
        or ids.n_unique() != len(ids)
    ):
        raise GmlError(
            "INVALID_ROW_IDS",
            f"第 {index} 张表的原行号必须非空且唯一。确认顺序后也可按行位置合并。",
            port="tables",
            details={"index": index - 1},
        )


def check_match(order, index):
    if None not in order:
        return
    raise GmlError(
        "ROW_ID_MISMATCH",
        f"第 {index} 张表与第一张表的原行号不同。请按原行号取交集，或核对顺序后按行位置合并。",
        port="tables",
        details={"index": index - 1},
    )


def require_overlap(count):
    if not count:
        raise GmlError(
            "NO_COMMON_ROWS",
            "各表没有共同的原行号。请核对来源或调整行对齐方式。",
            field="align",
        )
