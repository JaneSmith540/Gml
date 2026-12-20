"""从原表同时取出所需的列，保留行号和改名后的目标列。"""

import polars as pl

from package.shared._error.select import check_selection
from package.shared.rows import DataSlice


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
    # 变更列后不沿用旧的折来源，以免重放时恢复已删除的列。
    result = DataSlice([data.get_column(old).alias(new) for old, new in pairs])
    prediction = "原行号" in data and "预测值" in data
    if hasattr(data, "row_ids"):
        result.row_ids = data.row_ids.clone()
    elif prediction:
        result.row_ids = data["原行号"].clone()

    target = getattr(data, "target", "") or ("实际值" if prediction else "target")
    result.target = next((new for old, new in pairs if old == target), "")
    if result.target or prediction:
        result.task = getattr(data, "task", "auto")
    return result
