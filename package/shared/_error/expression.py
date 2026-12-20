"""把表达式错误定位到输入表或公式参数。"""

from contextlib import contextmanager
from typing import NoReturn

import polars as pl

from .base import GmlError


def invalid(message: str) -> NoReturn:
    raise GmlError("INVALID_EXPRESSION", message, field="expression")


def missing(name: str) -> NoReturn:
    raise GmlError(
        "MISSING_COLUMNS",
        f"找不到列「{name}」。请对照输入表的列名修改表达式。",
        field="expression",
        details={"missing": [name]},
    )


@contextmanager
def calculating(data, text):
    if not isinstance(data, pl.DataFrame) or not data.width:
        raise GmlError("EXPECTED_TABLE", "请接入至少有一列的数据表。", port="data")
    if not isinstance(text, str) or not text.strip():
        invalid('请填写表达式，例如 df["target"].sum()。')
    if len(text) > 2048 or len(text.strip().splitlines()) != 1:
        invalid("请填写一行表达式，最多 2048 个字符。")
    try:
        yield
    except GmlError:
        raise
    except (SyntaxError, RecursionError) as exc:
        raise GmlError(
            "EXPRESSION_SYNTAX",
            "表达式语法有误。请检查引号、括号和运算符。",
            field="expression",
            details={"offset": getattr(exc, "offset", None)},
        ) from exc
    except (pl.exceptions.PolarsError, ArithmeticError, TypeError, ValueError) as exc:
        raise GmlError(
            "EXPRESSION_FAILED",
            "计算失败。请核对列的类型、运算符和方法参数。",
            field="expression",
        ) from exc
