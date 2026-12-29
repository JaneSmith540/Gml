"""工作流只携带内置算法名与 JSON 参数，按需加载 sklearn。"""

from functools import cache
from inspect import signature

from package.shared._error import operation as checks

from .registry import OPERATIONS


@cache
def _classes():
    from sklearn.utils.discovery import all_estimators

    return {
        name: cls
        for name, cls in all_estimators()
        if name in OPERATIONS or name in {"LogisticRegression", "Ridge"}
    }


def construct(method, params):
    cls = _classes()[method]
    fields = signature(cls).parameters
    for name in params:
        checks.require(
            name in fields
            and name
            not in {
                "memory",
                "input",
                "n_jobs",
                "callback",
                "force_int_remainder_cols",
                "dissimilarity",
            },
            f"{method} 不支持设置参数「{name}」。",
            f"kwargs.{name}",
        )
        if isinstance(fields[name].default, tuple) and isinstance(params[name], list):
            params[name] = tuple(params[name])
        if name == "dtype":
            import numpy as np

            checks.require(
                params[name] in ("float64", "float32", "int64", "int32"),
                "请使用 float64、float32、int64 或 int32。",
                "kwargs.dtype",
            )
            params[name] = np.dtype(params[name]).type
    if "random_state" in fields:
        params.setdefault("random_state", 42)
    return cls(**params)


def base_estimator(params):
    """特征选择和参数搜索共用的受限监督模型。"""
    name = params.pop("estimator")
    checks.require(
        name in ("LogisticRegression", "Ridge"),
        "基础模型请选择 LogisticRegression 或 Ridge。",
        "kwargs.estimator",
    )
    options = params.pop("estimator_params", {})
    checks.require(
        isinstance(options, dict),
        "请用 JSON 对象设置基础模型参数。",
        "kwargs.estimator_params",
    )
    return construct(name, options)
