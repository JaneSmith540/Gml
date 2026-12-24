"""训练任务的默认指标、比较方向和显示格式。"""

from dataclasses import dataclass

from .._error.tasks import check_metric_task


@dataclass(frozen=True)
class MetricSpec:
    label: str
    minimize: bool = False
    summary_label: str = ""
    value_format: str = ".4g"


METRICS = {
    "accuracy": MetricSpec("准确率", value_format=".2%"),
    "precision_macro": MetricSpec("宏平均精确率"),
    "recall_macro": MetricSpec("宏平均召回率"),
    "f1_macro": MetricSpec("宏平均 F1"),
    "mae": MetricSpec("平均绝对误差 MAE", minimize=True),
    "rmse": MetricSpec("均方根误差 RMSE", minimize=True, summary_label="均方根误差"),
    "r2": MetricSpec("决定系数 R²"),
}

# 第一项用于摘要。报告和分折表沿用原有列顺序。
TASK_METRICS = {
    "classification": ("accuracy", "precision_macro", "recall_macro", "f1_macro"),
    "regression": ("rmse", "mae", "r2"),
}


def metric_keys(task: str) -> tuple[str, ...]:
    check_metric_task(task, TASK_METRICS)
    return TASK_METRICS[task]
