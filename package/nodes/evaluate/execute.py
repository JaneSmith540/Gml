"""整体指标使用全部样本，分折指标在每一折内单独计算。"""

from dataclasses import dataclass

import polars as pl

from package.shared._error import evaluate as checks
from package.shared._error.node import importing_sklearn
from package.shared.ml.metrics import METRICS, metric_keys
from package.shared.tasks import task_for


@dataclass
class Report:
    task: str
    metrics: dict[str, float | None]
    folds: pl.DataFrame


def _classification(y, p, metrics):
    actual, predicted = y.to_numpy(), p.to_numpy()
    precision, recall, f1, _ = metrics.precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0
    )
    return {
        "accuracy": float(metrics.accuracy_score(actual, predicted)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
    }


def _regression(y, p, metrics):
    # 先转成浮点数，避免整型相减或平方时溢出。
    actual, predicted = y.cast(pl.Float64).to_numpy(), p.cast(pl.Float64).to_numpy()
    return {
        "mae": float(metrics.mean_absolute_error(actual, predicted)),
        "rmse": float(metrics.root_mean_squared_error(actual, predicted)),
        "r2": float(metrics.r2_score(actual, predicted))
        if actual.max() != actual.min()
        else None,
    }


_SCORERS = {"classification": _classification, "regression": _regression}


def evaluate_table(
    data: pl.DataFrame, *, task="auto", actual="实际值", predicted="预测值"
) -> Report:
    """按指定列评估。自动判断时优先沿用模型的任务类型。"""
    if task == "auto":
        task = getattr(data, "task", "") or "auto"
    checks.check_table(data, actual, predicted)
    task = task_for(data[actual], task)
    keys = metric_keys(task)
    scorer = _SCORERS[task]
    score_keys = [key for key in METRICS if key in keys]
    with importing_sklearn():
        from sklearn import metrics

    def score(frame):
        with checks.scoring(task):
            scores = scorer(frame[actual], frame[predicted], metrics)
            values = {key: scores[key] for key in score_keys}
            checks.check_scores(values)
            return values

    overall = score(data)
    folds = pl.DataFrame()
    if "折号" in data.columns:
        columns = list(dict.fromkeys(["折号", actual, predicted]))
        rows = [
            {"折号": part["折号"][0], "行数": part.height, **score(part)}
            for part in data[columns].partition_by("折号")
        ]
        folds = pl.DataFrame(rows, infer_schema_length=None).sort("折号")
    return Report(task, overall, folds)
