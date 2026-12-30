"""按列统计整张表，保留输入列的顺序。"""

import polars as pl

from package.shared.profile import overview


def profile_table(data: pl.DataFrame) -> pl.DataFrame:
    """保留旧工作流的八个输出字段和原列顺序。"""
    return overview(data)
