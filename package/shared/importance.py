"""预览只读取已拟合的权重。置换时使用带目标值的验证表，不参与训练。"""

from math import isclose, isfinite

from ._error import evaluate, importance as checks
from ._error.node import importing_sklearn
from ._error.prediction import fitted_model
from .ml.metrics import METRICS, PERMUTATION_METRICS


def _input_columns(fitted):
    rules = fitted.preprocessor
    if (
        fitted.task not in PERMUTATION_METRICS
        or not rules
        or not isinstance(rules.target, str)
        or not rules.target
        or not rules.steps
    ):
        return []
    # 处理后的特征均为数值，后续步骤可以忽略部分列。只追溯最终保留的列。
    origins = rules.original_columns
    if not origins:
        return []
    return list(dict.fromkeys(origins[name] for name in rules.columns))


def _coefficients(fitted, width):
    model = fitted.model
    name = type(model).__name__
    # 只读取特征轴已知的线性模型。核 SVC 的多分类系数按类别对排列，
    # 即使三个类别恰好返回三行，也无法把每行解释为单个类别。
    if name in ("SVC", "NuSVC", "SVR", "NuSVR"):
        if model.kernel != "linear" or len(getattr(model, "classes_", ())) > 2:
            return None
    elif not (
        type(model).__module__.startswith("sklearn.linear_model.")
        or name in ("LinearSVC", "LinearSVR", "LinearDiscriminantAnalysis")
        or (
            fitted.task == "regression"
            and name in ("PLSRegression", "PLSCanonical", "CCA")
        )
    ):
        return None
    matrix = getattr(model, "coef_", None)
    if matrix is None or matrix.ndim not in (1, 2):
        return None
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[1] != width or matrix.shape[0] * width > 100_000:
        return None
    # 稀疏矩阵的 size 只统计非零项。先按实际形状限量，再展开预览。
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    classes = []
    if fitted.task == "classification":
        classes = [str(label) for label in model.classes_]
        if len(classes) == 2 and len(matrix) == 1:
            classes = classes[1:]
    if len(matrix) != (len(classes) or 1):
        return None
    values = matrix.tolist()
    if not all(isfinite(value) for row in values for value in row):
        return None
    return {"values": values, "classes": classes}


def model_importance(fitted):
    """区分处理后的模型特征和置换时使用的原始列。"""
    methods = []
    result = {"importanceMethods": methods}
    if fitted.preprocessor is None:
        return result
    width = len(fitted.preprocessor.columns)
    weights = getattr(fitted.model, "feature_importances_", None)
    if weights is not None and len(weights) == width:
        values = [float(n) for n in weights]
        if all(isfinite(n) and n >= 0 for n in values) and sum(values) > 0:
            methods.append("impurity")
            result["importance"] = values
            result["importanceIsShare"] = isclose(sum(values), 1)
    columns = _input_columns(fitted)
    if columns:
        coefficients = _coefficients(fitted, width)
        if coefficients is not None:
            methods.append("coefficient")
            result["coefficients"] = coefficients
        methods.append("permutation")
        result["permutationColumns"] = columns
        result["permutationMetrics"] = list(PERMUTATION_METRICS[fitted.task])
    return result


def permutation(fitted, data, *, metric, repeats, seed):
    """按原始列置换。正数表示打乱这一列后模型表现变差。"""
    fitted = fitted_model(fitted, port="model")
    columns = _input_columns(fitted)
    checks.check_options(fitted.task, columns, metric, repeats, seed)
    checks.check_validation(data, fitted, columns, metric, repeats)
    with importing_sklearn():
        import numpy as np
        from sklearn import metrics

    score = {
        "accuracy": metrics.accuracy_score,
        "f1_macro": lambda y, pred: metrics.f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "mae": metrics.mean_absolute_error,
        "rmse": metrics.root_mean_squared_error,
        "r2": metrics.r2_score,
    }[metric]
    y = data[fitted.preprocessor.target].to_numpy()
    if fitted.task == "regression":
        y = y.astype(float)
    # 串联预处理时，第一步仍需接收后来被忽略的列。
    features = data[fitted.preprocessor.steps[0].inputs]
    rng = np.random.default_rng(seed)
    direction = -1 if METRICS[metric].minimize else 1
    changes = np.empty((repeats, len(columns)))
    with evaluate.scoring(fitted.task):
        baseline = float(score(y, fitted.predict(features)))
        evaluate.check_scores({metric: baseline})
        for i in range(repeats):
            # 同一轮对各列使用相同的行顺序。每次只打乱一列，再用原有规则编码。
            order = rng.permutation(data.height)
            for j, name in enumerate(columns):
                shuffled = features.with_columns(features[name].gather(order))
                value = score(y, fitted.predict(shuffled))
                changes[i, j] = direction * (baseline - value)
        values = changes.mean(axis=0).tolist()
        std = changes.std(axis=0).tolist()
        evaluate.check_scores(dict(enumerate(values + std)))
    return {
        "columns": columns,
        "values": values,
        "std": std,
        "baseline": baseline,
        "metric": metric,
        "repeats": repeats,
        "seed": seed,
        "rows": data.height,
    }
