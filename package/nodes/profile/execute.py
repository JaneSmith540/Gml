"""按列统计整张表，保留输入列的顺序。"""

import polars as pl

from package.shared._error.profile import check_table


_SCHEMA = {
    "列名": pl.String,
    "类型": pl.String,
    "空值数": pl.UInt64,
    "空值比例": pl.Float64,
    "唯一值数": pl.UInt64,
    "最小值": pl.Float64,
    "平均值": pl.Float64,
    "最大值": pl.Float64,
}


def _profile(column: pl.Series):
    # 避免 Polars 把形如 ^...$ 的列名解释为正则表达式。
    values = column.alias("value")
    if values.dtype.is_float():
        values = values.fill_nan(None)
    missing = values.null_count()
    numeric = values.dtype.is_numeric()
    return (
        column.name,
        str(column.dtype),
        missing,
        missing / len(column) if len(column) else None,
        values.drop_nulls().n_unique(),
        values.min() if numeric else None,
        values.mean() if numeric else None,
        values.max() if numeric else None,
    )


def profile_table(data: pl.DataFrame) -> pl.DataFrame:
    """每个输入列生成一行。唯一值数和数值摘要都排除空值。"""
    check_table(data)
    rows = [_profile(column) for column in data.iter_columns()]
    return pl.DataFrame(rows, schema=_SCHEMA, orient="row")
