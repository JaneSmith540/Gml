"""保存已经生成的表格，不调用模型。"""

from pathlib import Path

import polars as pl

from package.shared._error.artifacts import check_table
from package.shared._error.prepare import check_labels
from package.shared.ml.tasks import MULTI_TARGET_TASKS, normalize_quantiles

from ..storage import store


def save_data(data: pl.DataFrame, *, directory) -> Path:
    """写入表格及列类型，保留文本编号的前导零。"""
    check_table(data)

    def write(folder):
        data.write_parquet(folder / "data.parquet")
        if hasattr(data, "row_ids"):
            data.row_ids.to_frame().write_parquet(folder / "row_ids.parquet")
        metadata = {
            "has_row_ids": hasattr(data, "row_ids"),
            "target": getattr(data, "target", ""),
            "rows": data.height,
            "columns": data.columns,
            "schema": {name: str(dtype) for name, dtype in data.schema.items()},
            "task": getattr(data, "task", "auto"),
        }
        if metadata["task"] == "forecasting":
            metadata["time_column"] = getattr(data, "time_column", "")
            metadata["series_column"] = getattr(data, "series_column", "")
        if metadata["task"] == "quantile":
            metadata["quantiles"] = normalize_quantiles(
                getattr(data, "quantiles", None), field="value"
            )
        if metadata["task"] in MULTI_TARGET_TASKS:
            check_labels(getattr(data, "labels", None), field="value")
            metadata["labels"] = data.labels
        return metadata

    return store(directory, "Table", write)
