"""校验算法入口，阻止参数指向本地文件或可执行代码。"""

from contextlib import contextmanager
import json

import polars as pl

from .base import GmlError
from .missing import require_complete


def check_numeric_input(x, names, method):
    import numpy as np

    if np.isfinite(x).all():
        return
    require_complete(pl.DataFrame(x, schema=names, orient="row"), method, "算法处理")
    input_table(False, "请先移除无穷值。")


def require(ok, message, field="kwargs"):
    if not ok:
        raise GmlError("INVALID_OPERATION", message, field=field)


def input_table(ok, message):
    if not ok:
        raise GmlError("INVALID_OPERATION_DATA", message, port="data")


def options(kwargs):
    if kwargs is None:
        return {}
    require(isinstance(kwargs, dict), "算法参数应为 JSON 对象。")
    try:
        # 仅保留普通 JSON 值，禁止 Python 调用方传入函数或自定义对象。
        return json.loads(json.dumps(kwargs, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise GmlError(
            "INVALID_OPERATION",
            "请使用有限数字、文本等 JSON 值填写算法参数。",
            field="kwargs",
        ) from exc


@contextmanager
def running(method, inputs):
    try:
        yield
    except GmlError:
        raise
    except (
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        IndexError,
        KeyError,
        AttributeError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise GmlError(
            "OPERATION_FAILED",
            f"{method} 运行失败。请核对算法参数和输入。{inputs}",
            field="kwargs",
            details={"reason": str(exc)[:300]},
        ) from exc
