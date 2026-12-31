"""用模型携带的摘要预览训练规模和损失记录，不读取样本。"""

from math import isfinite
from numbers import Real

import polars as pl

from package.shared import table_preview
from package.shared.importance import model_importance
from package.shared.ml.tasks import task_label
from package.shared.training import TrainingResult

_MAX_CURVE_POINTS = 500


def _loss_series(model, field):
    values = getattr(model, field, None)
    if not isinstance(values, (list, tuple)) and getattr(values, "ndim", 0) != 1:
        return None
    if len(values) and all(
        isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)
        for value in values
    ):
        return values
    return None


def _curve_indices(losses, validation):
    """始终保留首尾。长曲线在每段保留各条线的高低点，按实际轮次对齐。"""
    total = len(losses)
    if total <= _MAX_CURVE_POINTS:
        return range(total)
    series = (losses,) if validation is None else (losses, validation)
    buckets = (_MAX_CURVE_POINTS - 2) // (2 * len(series))
    indices = {0, total - 1}
    for i in range(buckets):
        start = 1 + (total - 2) * i // buckets
        end = 1 + (total - 2) * (i + 1) // buckets
        for values in series:
            indices.add(min(range(start, end), key=values.__getitem__))
            indices.add(max(range(start, end), key=values.__getitem__))
    return sorted(indices)


def _training_curve(model):
    """只使用已知含义的训练历史。验证准确率、R² 和最终损失不能代替逐轮损失。"""
    name = type(model).__name__
    validation = None
    sign = 1
    if name in ("MLPClassifier", "MLPRegressor"):
        if getattr(model, "solver", None) not in ("adam", "sgd"):
            return None
        unit = "epoch"
        losses = _loss_series(model, "loss_curve_")
    elif name in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
        unit = "iteration"
        losses = _loss_series(model, "train_score_")
    elif name in ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor"):
        # 仅按损失早停时，记录的是负损失。下标 0 对应第一轮迭代前的常数预测。
        if getattr(model, "scoring", None) != "loss":
            return None
        unit = "iteration"
        sign = -1
        losses = _loss_series(model, "train_score_")
        if losses is None or len(losses) < 2:
            return None
        scores = _loss_series(model, "validation_score_")
        if scores is not None and len(scores) == len(losses):
            validation = scores[1:]
        losses = losses[1:]
    else:
        return None
    if losses is None:
        return None
    points = []
    for index in _curve_indices(losses, validation):
        point = {"step": index + 1, "loss": sign * float(losses[index])}
        if validation is not None:
            point["validationLoss"] = sign * float(validation[index])
        points.append(point)
    return {"unit": unit, "points": points, "total": len(losses)}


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
    """只读已拟合的参数、训练记录与重要性。禁止为了展示再做预测或拟合。"""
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
    curve = _training_curve(model)
    if curve is not None:
        details["trainingCurve"] = curve
    fitted = result.fitted if isinstance(result, TrainingResult) else result
    if fitted.preprocessor is None or fitted.preprocessor.columns == columns:
        details.update(model_importance(fitted))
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
