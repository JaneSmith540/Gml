"""切片携带原始行号。行号放在表格之外，不占用用户的列名。"""

import polars as pl

from .ml.tasks import quantile_column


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
        if hasattr(self, "quantiles"):
            result.quantiles = self.quantiles
        result.fold_source, result.fold_side = self.fold_source, self.fold_side
        return result


def changed_columns(data: pl.DataFrame, columns, *, pairs=None) -> DataSlice:
    """列变更保留当前行的编号与目标，不再重放变更前的分折数据。"""
    result = DataSlice(columns)
    levels = tuple(
        q for q in getattr(data, "quantiles", ()) if quantile_column(q) in result.columns
    )
    prediction = "原行号" in data and ("预测值" in data or bool(levels))
    if hasattr(data, "row_ids"):
        result.row_ids = data.row_ids.clone()
    elif prediction:
        result.row_ids = data["原行号"].clone()

    target = getattr(data, "target", "") or ("实际值" if prediction else "target")
    if pairs is not None:
        target = next((new for old, new in pairs if old == target), "")
    if target in result.columns:
        result.target = target
    if levels:
        result.task, result.quantiles = "quantile", levels
    elif (result.target or prediction) and getattr(data, "task", "") != "quantile":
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
    if levels := getattr(data, "quantiles", ()):
        result.task, result.quantiles = "quantile", levels
    return result
