"""按列拟合数值填补和标准化方法。自定义公式只允许指定变量和基本算术。"""

import ast
import math
import operator

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils.validation import check_array

from ._error.prepare import (
    calculating_formula,
    check_scale_data,
    column_formula,
    invalid_formula,
    parse_formula,
)

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_STATISTICS = {
    "mean": np.nanmean,
    "std": np.nanstd,
    "min": np.nanmin,
    "max": np.nanmax,
    "median": np.nanmedian,
}


def _calculate(node, x, stats):
    if isinstance(node, ast.Name):
        return x if node.id == "x" else stats[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if math.isfinite(node.value):
            return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _calculate(node.operand, x, stats)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = _calculate(node.left, x, stats)
        right = _calculate(node.right, x, stats)
        return _OPERATORS[type(node.op)](left, right)
    invalid_formula("标准化公式只支持变量、有限数字、括号和加减乘除，请移除其他写法。")


class FormulaScaler(TransformerMixin, BaseEstimator):
    """放在缺失值填补之后。每次拟合只保存公式用到的逐列统计量。"""

    column = None  # 兼容此前保存的整表公式。

    def __init__(self, formula, column=None):
        self.formula = formula
        self.column = column

    def fit(self, X, y=None):
        with column_formula(self.column):
            self.expression_, names = parse_formula(self.formula, _STATISTICS)
            if names.intersection(_STATISTICS) and np.isnan(X).all(axis=0).any():
                invalid_formula(
                    "整列数值都缺失，无法计算公式中的统计量。请先填补缺失值。"
                )
        self.stats_ = {
            name: function(X, axis=0)
            for name, function in _STATISTICS.items()
            if name in names
        }
        return self

    def transform(self, X):
        # 分批限制中间数组大小。每一批都沿用拟合时的统计量。
        result = np.empty_like(X, dtype=float)
        size = max(1, 1_000_000 // X.shape[1])
        with (
            column_formula(self.column),
            calculating_formula(),
            np.errstate(divide="raise", invalid="raise", over="raise"),
        ):
            for start in range(0, len(X), size):
                rows = slice(start, start + size)
                result[rows] = _calculate(self.expression_, X[rows], self.stats_)
                if not (np.isfinite(result[rows]) | np.isnan(X[rows])).all():
                    invalid_formula(
                        "标准化结果含有无穷值或缺失值，请检查公式和输入数值。"
                    )
        return result


class _ByColumn(TransformerMixin, BaseEstimator):
    """同一方法的列一起拟合，转换后按原位置写回。"""

    def __init__(self, groups, impute=False):
        self.groups = groups
        self.impute = impute

    def fit(self, X, y=None):
        self.fitted_ = []
        if self.impute:
            self.statistics_ = np.full(X.shape[1], np.nan)
        for indices, transformer in self.groups:
            if transformer is None:
                continue
            transformer.fit(X[:, indices])
            self.fitted_.append((indices, transformer))
            if self.impute:
                self.statistics_[indices] = transformer.statistics_
        return self

    def transform(self, X):
        if self.impute:
            check_array(X, ensure_all_finite="allow-nan")
        result = X.copy()
        for indices, transformer in self.fitted_:
            result[:, indices] = transformer.transform(X[:, indices])
        return result


def _imputer(method):
    if method == "keep":
        return None
    return SimpleImputer(
        strategy="constant" if method == "zero" else method,
        fill_value=0,
        keep_empty_features=True,
    )


def _scaler(method, formula, column):
    if formula is not None:
        return FormulaScaler(formula, column)
    if method == "minmax":
        return MinMaxScaler()
    if method == "zscore":
        return StandardScaler()


def numeric_pipeline(frame, settings):
    default = "zscore" if settings["standardize"] else "none"
    if settings["minmax"]:
        default = "minmax"
    fills, scales = {}, {}
    for index, name in enumerate(frame.columns):
        rule = settings["column_rules"].get(name, {})
        fill = rule.get("fill", settings["numeric"])
        fills.setdefault(fill, []).append(index)
        if "formula" in rule:
            scale = ("custom", rule["formula"], name)
        elif "scaling" in rule:
            scale = (rule["scaling"], None, None)
        else:
            scale = (default, settings["formula"], None)
        if fill == "keep" and scale[1] is None and scale[0] != "none":
            check_scale_data(name, frame[name])
        scales.setdefault(scale, []).append(index)

    # 只有一种方法时沿用原来的流水线，避免复制整张表。
    imputers = [(cols, _imputer(key)) for key, cols in fills.items()]
    scalers = [(cols, _scaler(*key)) for key, cols in scales.items()]
    imputer = imputers[0][1] if len(imputers) == 1 else None
    scaler = scalers[0][1] if len(scalers) == 1 else _ByColumn(scalers)
    steps = [imputer if imputer is not None else _ByColumn(imputers, impute=True)]
    if scaler is not None:
        steps.append(scaler)
    return make_pipeline(*steps)
