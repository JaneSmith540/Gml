"""检查 sklearn 返回的样本能否安全转成表格。"""

from contextlib import contextmanager

import numpy as np
import polars as pl

from .base import GmlError


def features(value):
    if value is None:
        raise GmlError(
            "MISSING_DATASET_FEATURES",
            "数据包没有 data 或 X 表格，请选择返回逐行样本的函数。",
        )


def signal(parts):
    if len(parts) != 3 or not all(isinstance(v, np.ndarray) for v in parts):
        raise GmlError(
            "INVALID_DATASET_SIGNAL", "无法识别这组返回值，请提供一张表或 (X, y)。"
        )


def pair(value):
    if len(value) < 2:
        raise GmlError(
            "INCOMPLETE_DATASET_PAIR", "数据元组缺少输入或目标，请提供 (X, y)。"
        )


def sparse(shape, itemsize):
    """在展开稀疏矩阵之前检查需要分配的内存。"""
    if len(shape) != 2:
        raise GmlError("INVALID_SPARSE_SHAPE", "请将稀疏输入整理为二维矩阵。")
    rows, columns = map(int, shape)
    cells = rows * columns
    if columns > 2048 or cells > 20_000_000 or cells * itemsize > 128 * 1024**2:
        raise GmlError(
            "SPARSE_MATRIX_TOO_LARGE",
            f"稀疏矩阵有 {rows:,} 行、{columns:,} 列，展开后过大。"
            "请先减少样本或特征，或在 Python 中直接使用稀疏矩阵。",
            details={"rows": rows, "columns": columns},
        )


def pandas_frame(value):
    import pandas as pd

    if not isinstance(value, pd.DataFrame):
        raise GmlError("INVALID_PANDAS_INPUT", "请提供 pandas 的 DataFrame 或 Series。")


def array(value):
    if not isinstance(value, np.ndarray) or value.ndim not in (1, 2):
        raise GmlError(
            "INVALID_DATASET_SHAPE",
            "只支持一维样本或二维表格。图像、张量等数据请先按样本提取特征。",
        )
    if value.dtype.kind in "cV":
        raise GmlError(
            "UNSUPPORTED_ARRAY_TYPE", "请先把复数或结构化字段拆成普通数值列。"
        )


def column(dtype):
    if dtype.is_nested() or dtype == pl.Object:
        raise GmlError(
            "NESTED_DATASET_COLUMN",
            "表格中含有嵌套数据，请先把每个字段整理成一个数值或一段文本。",
        )


def shape(rows, width, expected_rows):
    if not rows or not width:
        raise GmlError("EMPTY_DATASET", "数据为空，请增加样本或特征。")
    if expected_rows is not None and rows != expected_rows:
        raise GmlError(
            "ROW_COUNT_MISMATCH",
            f"输入有 {expected_rows} 行，目标有 {rows} 行。请为每行样本提供对应的目标。",
            details={"inputRows": expected_rows, "targetRows": rows},
        )


@contextmanager
def conversion():
    try:
        yield
    except GmlError:
        raise
    except UnicodeError as exc:
        raise GmlError(
            "INVALID_DATASET_ENCODING",
            "字节列无法按 UTF-8 解码，请先把文本转换为 UTF-8。",
        ) from exc
    except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise GmlError(
            "DATASET_CONVERSION_FAILED",
            "无法转换为表格。请检查每行的列数和每列的数据类型是否一致。",
        ) from exc
