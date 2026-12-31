"""整体指标保留原值，分折表按页显示。"""

from package.shared.ml.metrics import metric_keys
from package.shared.table_preview import preview as table_preview

from .execute import Report


def summary(result: Report) -> str:
    key = metric_keys(result.task)[0]
    metric = result.metric(key)
    label = metric.summary_label or metric.label
    return f"{label} {result.metrics[key]:{metric.value_format}}"


def folds_table(result: Report):
    """各折得分在预览和整表导出时使用相同的列名。"""
    return result.folds.rename(
        {k: result.metric(k).label for k in result.folds.columns if k in result.metrics}
    )


def preview(result: Report, offset: int = 0, limit: int = 25) -> dict:
    info = {
        "summary": summary(result),
        "task": result.task,
        "metrics": result.metrics.copy(),
        "stats": [
            {"label": result.metric(k).label, "value": v}
            for k, v in result.metrics.items()
        ],
        "folds": table_preview(folds_table(result), offset, limit),
    }
    if result.confusion_matrix is not None:
        info["confusionMatrix"] = result.confusion_matrix
    return info
