"""数据结构声明错误与不支持的对象。"""

from typing import NoReturn

from .base import GmlError


def check_format(name):
    if (
        not isinstance(name, str)
        or not name
        or name.strip() != name
        or not name.isprintable()
    ):
        raise GmlError(
            "INVALID_DATA_FORMAT", "请填写数据结构名称，例如 Table。", field="format"
        )


def unknown_data(value) -> NoReturn:
    raise GmlError(
        "UNKNOWN_DATA_FORMAT",
        f"无法识别 {type(value).__name__} 的数据结构。请通过 formats 声明对应的格式。",
        field="value",
    )
