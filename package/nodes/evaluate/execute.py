"""整体指标使用全部样本，分折指标在每一折内单独计算。"""

from dataclasses import dataclass
from math import fsum

import polars as pl

from package.shared._error import evaluate as checks
from package.shared._error.node import importing_sklearn
from package.shared.ml.metrics import METRICS, metric_keys, metric_spec
from package.shared.ml.tasks import (
    MULTI_TARGET_TASKS,
    actual_label_column,
    predicted_label_column,
    quantile_column,
)
from package.shared.tasks import task_for

_MAX_MATRIX_CLASSES = 50


@dataclass
class Report:
    task: str
    metrics: dict[str, float | None]
    folds: pl.DataFrame
    quantiles: tuple[float, ...] = ()
    labels: tuple[str, ...] = ()
    confusion_matrix: dict | None = None

    def metric(self, key):
        return metric_spec(key, self.quantiles, task=self.task)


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


def _confusion_matrix(y, p, metrics):
    from sklearn.utils.multiclass import unique_labels

    actual, predicted = y.to_numpy(), p.to_numpy()
    # 先取两列的类别并集，再决定是否分配方阵。按原类型排序后才转成显示文本。
    labels = unique_labels(actual, predicted)
    if len(labels) > _MAX_MATRIX_CLASSES:
        return {"classCount": len(labels)}
    if len(labels) == 1:
        counts = [[len(actual)]]
    else:
        counts = metrics.confusion_matrix(actual, predicted, labels=labels).tolist()
    return {"labels": [str(label) for label in labels], "counts": counts}


def _multilabel(frame, actuals, predictions, metrics):
    # 按标签名配对。即使某一折全是 0，也保留每个标签的权重。
    y = frame[actuals].cast(pl.UInt8).to_numpy()
    p = frame[predictions].cast(pl.UInt8).to_numpy()
    return {
        "subset_accuracy": float(metrics.accuracy_score(y, p)),
        "hamming_loss": float(metrics.hamming_loss(y, p)),
        "f1_micro": float(metrics.f1_score(y, p, average="micro", zero_division=0)),
        "f1_macro": float(metrics.f1_score(y, p, average="macro", zero_division=0)),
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


def _multioutput(frame, actuals, predictions, labels, metrics):
    scores = [
        _regression(frame[actual], frame[predicted], metrics)
        for actual, predicted in zip(actuals, predictions, strict=True)
    ]
    # 逐列计算后等权平均。只要某个目标的 R² 未定义，整体 R² 也留空。
    keys = metric_keys("multioutput")
    values = []
    for key in keys:
        column = [score[key] for score in scores]
        values.append(None if None in column else fsum(column) / len(column))
    values.extend(score[key] for score in scores for key in keys)
    return dict(zip(metric_keys("multioutput", labels=labels), values, strict=True))


def _quantile(frame, actual, levels, metrics):
    y = frame[actual].cast(pl.Float64).to_numpy()
    losses = []
    for level in levels:
        prediction = frame[quantile_column(level)].cast(pl.Float64).to_numpy()
        loss = metrics.mean_pinball_loss(y, prediction, alpha=level)
        losses.append(float(loss))
    # 各分位等权。只有一个分位时，避免重复展示同一项得分。
    values = [sum(losses) / len(levels)]
    if len(levels) > 1:
        values.extend(losses)
    return dict(zip(metric_keys("quantile", levels), values, strict=True))


_SCORERS = {
    "classification": _classification,
    "regression": _regression,
    "forecasting": _regression,
}


def evaluate_table(
    data: pl.DataFrame, *, task="auto", actual="实际值", predicted="预测值"
) -> Report:
    """按指定列评估。自动判断时优先沿用模型的任务类型。"""
    if task == "auto":
        task = getattr(data, "task", "") or "auto"
    levels = checks.evaluation_quantiles(data, predicted) if task == "quantile" else ()
    labels = ()
    if task in MULTI_TARGET_TASKS:
        labels = checks.evaluation_labels(data, actual, predicted, task=task)
        actuals = [actual_label_column(label) for label in labels]
        predictions = [predicted_label_column(label) for label in labels]
    else:
        actuals = [actual]
        predictions = [quantile_column(q) for q in levels] if levels else [predicted]
    checks.check_table(data, actuals, predictions, task=task)
    if not labels and task != "forecasting":
        task = task_for(data[actual], task)
    keys = metric_keys(task)
    score_keys = [key for key in METRICS if key in keys]
    with importing_sklearn():
        from sklearn import metrics

    def score(frame):
        with checks.scoring(task):
            if levels:
                values = _quantile(frame, actual, levels, metrics)
            elif task == "multioutput":
                values = _multioutput(frame, actuals, predictions, labels, metrics)
            elif task == "multilabel":
                values = _multilabel(frame, actuals, predictions, metrics)
            else:
                scores = _SCORERS[task](frame[actual], frame[predicted], metrics)
                values = {key: scores[key] for key in score_keys}
            checks.check_scores(values)
            return values

    overall = score(data)
    matrix = None
    if task == "classification":
        with checks.scoring(task):
            matrix = _confusion_matrix(data[actual], data[predicted], metrics)
    folds = pl.DataFrame()
    if "折号" in data.columns:
        columns = list(dict.fromkeys(["折号", *actuals, *predictions]))
        rows = [
            {"折号": part["折号"][0], "行数": part.height, **score(part)}
            for part in data[columns].partition_by("折号")
        ]
        folds = pl.DataFrame(rows, infer_schema_length=None).sort("折号")
    return Report(task, overall, folds, levels, labels, matrix)
