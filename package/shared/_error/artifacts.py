"""核对工件类型，将写盘错误转成可操作的提示。"""

from contextlib import contextmanager
from pickle import PicklingError

import polars as pl

from .base import GmlError


def check_value(value, include_predictions, *, report_type):
    from ..preprocessing import Prepared, Preprocessor
    from ..training import Fitted, TrainingResult

    if not isinstance(
        value,
        (Fitted, TrainingResult, Prepared, Preprocessor, pl.DataFrame, report_type),
    ):
        raise GmlError(
            "UNSUPPORTED_ARTIFACT",
            "请选择训练好的模型、处理后的特征、预测表或评估结果。",
            field="value",
        )
    if not isinstance(include_predictions, bool) or (
        include_predictions and not isinstance(value, TrainingResult)
    ):
        raise GmlError(
            "INVALID_PREDICTION_OPTION",
            "只有保存完整训练结果时，才可以设置 include_predictions=True。",
            field="include_predictions",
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
