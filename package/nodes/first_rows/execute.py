"""按原始行序截取表格。"""

import polars as pl


def first_rows(data: pl.DataFrame, *, count=10) -> pl.DataFrame:
    """最多保留前 count 行，不修改原表。"""
    if type(count) is not int or count < 1:
        raise ValueError("「保留行数」需要正整数")
    return data.head(min(count, data.height))
