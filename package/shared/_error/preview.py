"""结果预览的错误提示。"""

from typing import NoReturn

from .base import GmlError


def unsupported_result() -> NoReturn:
    raise GmlError(
        "UNSUPPORTED_PREVIEW",
        "此结果暂不支持预览，请选择表格、模型、预处理器或评估结果。",
        field="target",
    )


def unavailable_fold() -> NoReturn:
    raise GmlError(
        "FOLD_UNAVAILABLE",
        "此结果没有多折数据。请查看分折切片、折外预测表或各折得分。",
        field="fold",
    )
