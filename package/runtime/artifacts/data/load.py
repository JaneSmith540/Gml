"""以普通表格读取原始数据或预测结果。"""

from pathlib import Path

import polars as pl

from package.shared._error.artifacts import loading, require_loaded
from package.shared._error.prepare import check_labels
from package.shared.ml.tasks import (
    MULTI_TARGET_TASKS,
    normalize_quantiles,
    predicted_label_column,
    quantile_column,
)
from package.shared.rows import DataSlice

from ..storage import read_json


def load_data(folder) -> pl.DataFrame:
    """从工件目录读取数据表。读取 predictions.csv 时自动推断列类型。"""
    with loading("数据表"):
        root = Path(folder)
        metadata = read_json(root / "metadata.json")
        if metadata.get("kind") == "Table":
            data = pl.read_parquet(root / "data.parquet", glob=False)
            require_loaded(
                metadata["schema"]
                == {name: str(dtype) for name, dtype in data.schema.items()}
                and metadata["rows"] == data.height
                and metadata["columns"] == data.columns,
                "数据表",
            )
            if metadata.get("has_row_ids") or metadata.get("target"):
                data = DataSlice(data)
                data.target = metadata.get("target", "")
            if metadata.get("has_row_ids"):
                ids = pl.read_parquet(root / "row_ids.parquet", glob=False)
                require_loaded(ids.shape == (data.height, 1), "原行号")
                data.row_ids = ids.to_series()
        else:
            require_loaded("predictions.csv" in metadata["files"], "数据表")
            data = pl.read_csv(root / "predictions.csv", glob=False)
            require_loaded(
                metadata.get("rows", metadata.get("prediction_rows")) == data.height
                and metadata.get("columns", data.columns) == data.columns,
                "数据表",
            )
        data.task = metadata.get("task", "auto")
        if data.task == "forecasting":
            time, series = metadata["time_column"], metadata["series_column"]
            require_loaded(
                isinstance(time, str)
                and isinstance(series, str)
                and (not time or time in data)
                and (not series or (time and series in data and series != time)),
                "时间列和序列标识列",
            )
            data.time_column, data.series_column = time, series
        if data.task == "quantile":
            levels = normalize_quantiles(metadata["quantiles"], field="folder")
            require_loaded(
                all(quantile_column(q) in data.columns for q in levels), "分位数预测列"
            )
            data.quantiles = levels
        if data.task in MULTI_TARGET_TASKS:
            check_labels(metadata["labels"], field="folder")
            data.labels = tuple(metadata["labels"])
            require_loaded(
                all(predicted_label_column(label) in data for label in data.labels),
                "各目标的预测列",
            )
        return data
