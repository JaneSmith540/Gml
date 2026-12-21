"""核对工件类型，将写盘错误转成可操作的提示。"""

from contextlib import contextmanager
from pickle import PickleError, PicklingError

import polars as pl

from .base import GmlError


def require_type(value, expected, label):
    if not isinstance(value, expected):
        raise GmlError(
            "UNSUPPORTED_ARTIFACT",
            f"请传入{label}。",
            field="value",
        )


def invalid_selection():
    raise GmlError(
        "INVALID_ARTIFACT_SELECTION",
        "请选择当前结果提供的保存方式。切换拼图后请重新选择。",
        field="kind",
    )


def check_table(data):
    require_type(data, pl.DataFrame, "数据表")
    if not data.width:
        raise GmlError("EXPECTED_TABLE", "请提供至少有一列的数据表。", field="value")
    if hasattr(data, "row_ids") and (
        not isinstance(data.row_ids, pl.Series) or len(data.row_ids) != data.height
    ):
        raise GmlError(
            "INVALID_ROW_IDS",
            "表格的原行号和数据行数不一致，请重新生成切片。",
            field="value",
        )
    for name, dtype in data.schema.items():
        if dtype == pl.Object:
            raise GmlError(
                "UNSUPPORTED_ARTIFACT",
                f"请将「{name}」列的 Python 对象转成可以保存的值。",
                field="value",
            )


def require_loaded(valid, label):
    if not valid:
        raise GmlError(
            "INVALID_ARTIFACT",
            f"{label}与工件说明不符，请检查文件类型和内容。",
            field="folder",
        )


def require_mapping(value, name):
    if not isinstance(value, dict):
        raise GmlError(
            "INVALID_ARTIFACT",
            f"「{name}」的内容应为 JSON 对象，请核对保存的文件。",
            field="folder",
        )


@contextmanager
def loading(label):
    try:
        yield
    except GmlError:
        raise
    except (
        OSError,
        PickleError,
        EOFError,
        KeyError,
        IndexError,
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
        pl.exceptions.PolarsError,
    ) as exc:
        raise GmlError(
            "ARTIFACT_READ_FAILED",
            f"无法读取{label}。请检查工件目录、文件完整性和依赖版本。",
            field="folder",
        ) from exc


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
