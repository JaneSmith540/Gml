"""按语法树逐项计算列与标量。方法名只能查找固定的 Polars 函数。"""

import ast
from math import isfinite
import operator

import polars as pl

from ._error.expression import invalid, missing


_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
}
_METHODS = {
    "sum": pl.Series.sum,
    "mean": pl.Series.mean,
    "min": pl.Series.min,
    "max": pl.Series.max,
    "median": pl.Series.median,
    "std": pl.Series.std,
    "count": pl.Series.count,
    "n_unique": pl.Series.n_unique,
    "null_count": pl.Series.null_count,
    "is_null": pl.Series.is_null,
    "is_not_null": pl.Series.is_not_null,
    "abs": pl.Series.abs,
}


def _column_name(node):
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        key = node.slice
        if node.value.id == "df" and isinstance(key, ast.Constant):
            if isinstance(key.value, str) and key.value.strip():
                return key.value
    invalid('请用 df["列名"] 指定一列，列名需要加引号。')


def _number(value):
    if isinstance(value, pl.Series) and value.dtype.is_numeric():
        return value
    if type(value) is int and -(2**63) <= value < 2**63:
        return value
    if type(value) is float and isfinite(value):
        return value
    invalid("算术运算只接受数值列和有限数字。请检查列类型和数值范围。")


def _call(data, node):
    if not isinstance(node.func, ast.Attribute) or node.keywords:
        invalid('请用支持的列方法，例如 df["target"].sum()。')
    column = _read(data, node.func.value)
    method = node.func.attr
    if not isinstance(column, pl.Series):
        invalid("请先选一列，再调用列方法。")
    if method in _METHODS and not node.args:
        return _METHODS[method](column)
    if method == "fill_null" and len(node.args) == 1:
        return column.fill_null(_read(data, node.args[0]))
    invalid(f"不支持列方法「{method}」或所填参数。请检查方法名和参数个数。")


def _read(data, node):
    if isinstance(node, ast.Subscript):
        name = _column_name(node)
        if name not in data.columns:
            missing(name)
        column = data.get_column(name)
        if column.dtype == pl.Object or column.dtype.is_nested():
            invalid(f"列「{name}」含有对象或嵌套值，请先拆分成普通列。")
        return column
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, bool)):
            return node.value
        return _number(node.value)
    if isinstance(node, ast.Call):
        return _call(data, node)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _number(_read(data, node.operand))
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        left, right = (_number(_read(data, part)) for part in (node.left, node.right))
        if isinstance(node.op, ast.Pow) and (
            type(right) is not int or not 0 <= right <= 8
        ):
            invalid("请用 0 到 8 之间的整数作为指数。")
        return _number(_ARITHMETIC[type(node.op)](left, right))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        compare = _COMPARE.get(type(node.ops[0]))
        if compare:
            return compare(_read(data, node.left), _read(data, node.comparators[0]))
    invalid('只支持取列、算术、比较和列方法，例如 df["原列"] + 5。')


def calculate(data: pl.DataFrame, text: str):
    """返回赋值列名和计算值。单纯取列或统计时没有赋值列名。"""
    tree = ast.parse(text.strip())
    if len(list(ast.walk(tree))) > 160:
        invalid("表达式过于复杂，请拆成几步计算。")
    if len(tree.body) == 1:
        node = tree.body[0]
        if isinstance(node, ast.Expr):
            return None, _read(data, node.value)
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            return _column_name(node.targets[0]), _read(data, node.value)
    invalid('每次只写一条表达式或赋值，例如 df["新列"] = df["原列"] + 5。')
