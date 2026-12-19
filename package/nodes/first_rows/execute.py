"""按原始行序截取表格。"""

import polars as pl

from package.shared._error.parameters import check_integer
from package.shared.rows import head


def first_rows(data: pl.DataFrame, *, count=10) -> pl.DataFrame:
    """最多保留前 count 行，不修改原表。"""
    check_integer("count", count, "保留行数", 1)
    return head(data, min(count, data.height))
