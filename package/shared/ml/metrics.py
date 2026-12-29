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
    "pinball_loss": MetricSpec("平均分位数损失", minimize=True),
    "subset_accuracy": MetricSpec("整行准确率", value_format=".2%"),
    "hamming_loss": MetricSpec("汉明损失", minimize=True),
    "f1_micro": MetricSpec("微平均 F1"),
}

# 第一项用于摘要。报告和分折表沿用原有列顺序。
TASK_METRICS = {
    "classification": ("accuracy", "precision_macro", "recall_macro", "f1_macro"),
    "regression": ("rmse", "mae", "r2"),
    "quantile": ("pinball_loss",),
    "multilabel": ("subset_accuracy", "hamming_loss", "f1_micro", "f1_macro"),
}


def metric_spec(key: str, quantiles: tuple[float, ...] = ()) -> MetricSpec:
    """多个分位数共用一个平均指标，另列出每个分位的损失。"""
    if key == "pinball_loss" and len(quantiles) == 1:
        return MetricSpec(f"{quantiles[0]} 分位数损失", minimize=True)
    if key.startswith("pinball_loss_"):
        level = key.removeprefix("pinball_loss_")
        return MetricSpec(f"{level} 分位数损失", minimize=True)
    return METRICS[key]


def metric_keys(task: str, quantiles: tuple[float, ...] = ()) -> tuple[str, ...]:
    check_metric_task(task, TASK_METRICS)
    if task == "quantile" and len(quantiles) > 1:
        return (*TASK_METRICS[task], *(f"pinball_loss_{q}" for q in quantiles))
    return TASK_METRICS[task]
