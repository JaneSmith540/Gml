"""只用模型携带的摘要预览训练规模，不读取样本。"""

from math import isfinite

import polars as pl

from package.shared import table_preview
from package.shared.ml.tasks import task_label
from package.shared.training import TrainingResult


def _rules(result):
    return (
        result.fitted.preprocessor
        if isinstance(result, TrainingResult)
        else result.preprocessor
    )


def summary(result):
    if isinstance(result, pl.DataFrame):
        return table_preview.summary(result)
    rules = _rules(result)
    selected = getattr(result, "requested_task", "auto")
    task = task_label(result.task if selected == "auto" else selected)
    if result.task == "forecasting":
        model = result.model
        detail = (
            f" · 协变量「{model.covariate_column}」" if model.covariate_column else ""
        )
        if model.interval:
            detail += f" · {model.interval} 预测区间"
        return f"{task} · {model.algorithm} · {len(model.histories)} 条序列 · 预测 {model.horizon} 步{detail}"
    if result.task == "quantile":
        task += f"（{'、'.join(map(str, result.model.quantiles))}）"
    elif result.task == "multilabel":
        task += f"（{len(rules.target)} 个标签）"
    elif result.task == "multioutput":
        task += f"（{len(rules.target)} 个目标）"
    return f"{task} · {result.model_id or type(result.model).__name__} · {len(rules.columns)} 个特征"


def model_details(result, columns):
    """只读已拟合的参数与重要性。禁止为了展示再做预测或拟合。"""
    model = result.model
    if hasattr(model, "get_params"):
        params = model.get_params(deep=False)
    elif result.task == "forecasting":
        params = {"horizon": model.horizon, "period": model.period}
    elif result.task == "quantile":
        params = {"quantiles": model.quantiles}
    else:
        params = {}
    details = {
        "task": task_label(result.task),
        "parameters": [
            {"name": key, "value": table_preview.display_value(value)}
            for key, value in params.items()
            if value is None or isinstance(value, (int, float, str, tuple, list, dict))
        ],
    }
    weights = getattr(model, "feature_importances_", None)
    if weights is not None and len(weights) == len(columns):
        values = [float(n) for n in weights]
        if all(isfinite(n) and n >= 0 for n in values) and sum(values) > 0:
            details["importance"] = values
    return details


def preview(result, offset=0, limit=25):
    if isinstance(result, pl.DataFrame):
        return table_preview.preview(result, offset, limit)
    if result.task == "forecasting":
        model = result.model
        return {
            "summary": summary(result),
            "model": model.algorithm,
            "task": result.task,
            "target": model.target,
            "rows": model.train_rows,
            "columns": [
                name
                for name in (
                    model.time_column,
                    model.series_column,
                    model.covariate_column,
                )
                if name
            ],
            "horizon": model.horizon,
            "series": len(model.histories),
            "period": model.period
            if model.algorithm == "SeasonalNaiveForecaster"
            else None,
        }
    rules = _rules(result)
    return {
        "summary": summary(result),
        "model": result.model_id or type(result.model).__name__,
        "task": result.task,
        "target": rules.target,
        "rows": rules.train_rows,
        "columns": rules.columns,
    }
