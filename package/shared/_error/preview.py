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


def check_columns(frame, names, limit):
    available = set(frame.columns)
    if (
        not isinstance(names, list)
        or not 1 <= len(names) <= limit
        or any(not isinstance(name, str) or name not in available for name in names)
        or len(set(names)) != len(names)
    ):
        raise GmlError(
            "INVALID_PREVIEW_COLUMNS",
            f"请从当前表中选择 1 至 {limit} 列查看统计。",
            field="columns",
        )


def unavailable_table() -> NoReturn:
    raise GmlError(
        "TABLE_UNAVAILABLE",
        "当前结果没有这张表。请从预览中选择数据表、切片、特征表或各折得分。",
        field="table",
    )


def columns_unavailable(key: str) -> NoReturn:
    raise GmlError(
        "COLUMNS_UNAVAILABLE",
        "这个出口没有可选列。请连接数据表或处理后的特征，也可以手填列名。",
        node_id=key,
    )


def export_in_path(key: str) -> NoReturn:
    raise GmlError(
        "COLUMN_SOURCE_EXPORT",
        "读取列名不会执行导出。请连接导出前的表或手填列名。",
        node_id=key,
    )
