"""从原表同时取出所需的列，保留行号和改名后的目标列。"""

import polars as pl

from package.shared._error.select import check_selection
from package.shared.rows import changed_columns


def select_columns(data: pl.DataFrame, *, columns=None) -> pl.DataFrame:
    """每对列名依次指定原列名和新列名。默认保留全部列。"""
    columns = {} if columns is None else columns
    check_selection(data, columns)
    pairs = columns.get("pairs")
    if not pairs or [tuple(pair) for pair in pairs] == [
        (key, key) for key in data.columns
    ]:
        return data

    # 直接取列以支持对调列名、同一列多次取用和名称恰好为 * 的列。
    selected = [data.get_column(old).alias(new) for old, new in pairs]
    return changed_columns(data, selected, pairs=pairs)
