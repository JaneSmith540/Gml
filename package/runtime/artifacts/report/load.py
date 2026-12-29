"""加载整体指标和可选的各折得分。"""

from pathlib import Path

import polars as pl

from package.nodes.evaluate.execute import Report
from package.shared._error.artifacts import loading, require_loaded
from package.shared._error.prepare import check_labels
from package.shared.ml.metrics import metric_keys
from package.shared.ml.tasks import MULTI_TARGET_TASKS, normalize_quantiles, task_label

from ..storage import read_json


def load_report(folder) -> Report:
    """只读评估结果，无需模型或预测表。"""
    with loading("评估结果"):
        root = Path(folder)
        metadata = read_json(root / "metadata.json")
        metrics = read_json(root / "metrics.json")
        count = metadata["folds"]
        if not count:
            folds = pl.DataFrame()
        elif "fold_scores.parquet" in metadata["files"]:
            folds = pl.read_parquet(root / "fold_scores.parquet", glob=False)
        else:
            folds = pl.read_csv(root / "fold_scores.csv", glob=False)
        require_loaded(folds.height == count, "评估结果")
        task = metadata["task"]
        levels = labels = ()
        if task == "quantile":
            levels = normalize_quantiles(metadata["quantiles"], field="folder")
        if task in MULTI_TARGET_TASKS:
            check_labels(metadata["labels"], field="folder")
            labels = tuple(metadata["labels"])
        if levels or labels or task == "forecasting":
            keys = set(metric_keys(task, levels, labels=labels))
            require_loaded(
                keys == metrics.keys() and (not count or keys.issubset(folds.columns)),
                f"{task_label(task)}评估指标",
            )
        return Report(task, metrics, folds, levels, labels)
