"""切片携带原始行号。行号放在表格之外，不占用用户的列名。"""

import polars as pl


class DataSlice(pl.DataFrame):
    row_ids: pl.Series
    target: str = ""
    task: str = "auto"
    fold_source = None
    fold_side = ""

    def clone(self):
        result = super().clone()
        if hasattr(self, "row_ids"):
            result.row_ids = self.row_ids.clone()
        result.target, result.task = self.target, self.task
        result.fold_source, result.fold_side = self.fold_source, self.fold_side
        return result


def changed_columns(data: pl.DataFrame, columns, *, pairs=None) -> DataSlice:
    """列变更保留当前行的编号与目标，不再重放变更前的分折数据。"""
    result = DataSlice(columns)
    prediction = "原行号" in data and "预测值" in data
    if hasattr(data, "row_ids"):
        result.row_ids = data.row_ids.clone()
    elif prediction:
        result.row_ids = data["原行号"].clone()

    target = getattr(data, "target", "") or ("实际值" if prediction else "target")
    if pairs is not None:
        target = next((new for old, new in pairs if old == target), "")
    if target in result.columns:
        result.target = target
    if result.target or prediction:
        result.task = getattr(data, "task", "auto")
    return result


def take_rows(data: pl.DataFrame, indices, *, columns: list[str]) -> DataSlice:
    """按当前表的下标取行，原表的首行编号为 1。"""
    result = DataSlice(data[columns][indices])
    if hasattr(data, "row_ids"):
        result.row_ids = data.row_ids.gather(indices)
    else:
        result.row_ids = pl.Series("原行号", indices, dtype=pl.Int64) + 1
    return result


def head(data: pl.DataFrame, count: int) -> pl.DataFrame:
    """取前几行时同步截取已有行号。"""
    result = data.head(count)
    if hasattr(data, "row_ids"):
        result.row_ids = data.row_ids.head(count)
    if isinstance(data, DataSlice):
        result.target, result.task = data.target, data.task
    return result
