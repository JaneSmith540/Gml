"""核对工件类型，将写盘错误转成可操作的提示。"""

from contextlib import contextmanager
from pickle import PicklingError

import polars as pl

from .base import GmlError


def check_value(value):
    from ..preprocessing import Prepared
    from ..training import Fitted

    if not isinstance(value, (Fitted, Prepared)):
        raise GmlError(
            "UNSUPPORTED_ARTIFACT", "请选择训练好的模型或处理后的特征。", field="value"
        )


@contextmanager
def saving():
    try:
        yield
    except GmlError:
        raise
    except (
        OSError,
        PicklingError,
        TypeError,
        ValueError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise GmlError(
            "ARTIFACT_WRITE_FAILED",
            "无法保存工件。请检查输出目录的写入权限、剩余空间和要保存的结果。",
            field="directory",
        ) from exc
