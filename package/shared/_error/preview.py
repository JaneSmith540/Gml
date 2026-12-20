"""结果预览的错误提示。"""

from typing import NoReturn

from .base import GmlError


def unsupported_result() -> NoReturn:
    raise GmlError(
        "UNSUPPORTED_PREVIEW",
        "此结果暂不支持预览，请选择表格、模型、预处理器或评估结果。",
        field="target",
    )
