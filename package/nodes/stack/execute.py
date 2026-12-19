"""按列名对齐，在第一张表末尾追加第二张表的记录。"""

import polars as pl

from package.shared._error.stack import stacking


def stack_tables(
    left: pl.DataFrame, right: pl.DataFrame, *, allow_missing: bool = False
) -> pl.DataFrame:
    """保留两张表的行序，由 Polars 为同名列选择兼容的类型。"""
    with stacking(left, right, allow_missing):
        return pl.concat([left, right], how="diagonal_relaxed")
