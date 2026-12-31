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

_REGRESSION_LABELS = {"rmse": "RMSE", "mae": "MAE", "r2": "R²"}

# 置换时每轮只计算一个指标。每项的第一个指标也是自动选择的默认值。
PERMUTATION_METRICS = {
    "classification": ("accuracy", "f1_macro"),
    "regression": tuple(_REGRESSION_LABELS),
}

# 第一项用于摘要。报告和分折表沿用原有列顺序。
TASK_METRICS = {
    "classification": ("accuracy", "precision_macro", "recall_macro", "f1_macro"),
    "regression": tuple(_REGRESSION_LABELS),
    "forecasting": tuple(_REGRESSION_LABELS),
    "multioutput": tuple(_REGRESSION_LABELS),
    "quantile": ("pinball_loss",),
    "multilabel": ("subset_accuracy", "hamming_loss", "f1_micro", "f1_macro"),
}


def metric_spec(
    key: str, quantiles: tuple[float, ...] = (), *, task: str | None = None
) -> MetricSpec:
    """多目标和分位数任务分别展示整体指标和各列的分数。"""
    if task == "multioutput":
        base, _, target = key.partition("_")
        name = _REGRESSION_LABELS[base]
        label = f"{target} · {name}" if target else f"平均 {name}"
        return MetricSpec(label, minimize=METRICS[base].minimize)
    if key == "pinball_loss" and len(quantiles) == 1:
        return MetricSpec(f"{quantiles[0]} 分位数损失", minimize=True)
    if key.startswith("pinball_loss_"):
        level = key.removeprefix("pinball_loss_")
        return MetricSpec(f"{level} 分位数损失", minimize=True)
    return METRICS[key]


def metric_keys(
    task: str, quantiles: tuple[float, ...] = (), *, labels: tuple[str, ...] = ()
) -> tuple[str, ...]:
    check_metric_task(task, TASK_METRICS)
    if task == "multioutput":
        # 使用完整列名。两个模型选择相同目标时，对比不依赖选列顺序。
        keys = TASK_METRICS[task]
        return (*keys, *(f"{key}_{target}" for target in labels for key in keys))
    if task == "quantile" and len(quantiles) > 1:
        return (*TASK_METRICS[task], *(f"pinball_loss_{q}" for q in quantiles))
    return TASK_METRICS[task]
