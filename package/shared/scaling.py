"""逐列计算标准化公式。只允许数值、指定的变量和基本算术。"""

import ast
import math
import operator

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from ._error.base import GmlError

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_STATISTICS = {
    "mean": np.mean,
    "std": np.std,
    "min": np.min,
    "max": np.max,
    "median": np.median,
}


def _invalid(message):
    raise GmlError("INVALID_SCALING_FORMULA", message, field="formula")


def _parse(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 256:
        _invalid("请填写不超过 256 个字符的标准化公式，例如 (x - mean) / std。")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        _invalid("无法读取标准化公式，请检查括号和运算符，例如 (x - mean) / std。")
    nodes = list(ast.walk(tree))
    if len(nodes) > 80:
        _invalid("标准化公式过于复杂，请减少运算步骤。")
    names = {node.id for node in nodes if isinstance(node, ast.Name)}
    if "x" not in names or names.difference(_STATISTICS, {"x"}):
        _invalid("标准化公式需要包含 x，统计量可用 mean、std、min、max 和 median。")
    return tree.body, names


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
    _invalid("标准化公式只支持变量、有限数字、括号和加减乘除，请移除其他写法。")


class FormulaScaler(TransformerMixin, BaseEstimator):
    """放在缺失值填补之后。每次拟合只保存公式用到的逐列统计量。"""

    def __init__(self, formula):
        self.formula = formula

    def fit(self, X, y=None):
        self.expression_, names = _parse(self.formula)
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
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                for start in range(0, len(X), size):
                    rows = slice(start, start + size)
                    result[rows] = _calculate(self.expression_, X[rows], self.stats_)
                    if not np.isfinite(result[rows]).all():
                        _invalid("标准化结果含有无穷值或缺失值，请检查公式和输入数值。")
        except (FloatingPointError, ZeroDivisionError, OverflowError):
            _invalid(
                "标准化公式出现除零或溢出，请检查分母和数值范围。常量列的 std 为 0。"
            )
        return result
