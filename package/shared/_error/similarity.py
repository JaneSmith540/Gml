"""检查配对文本、阈值和输出列，避免覆盖已有数据。"""

import polars as pl

from .base import GmlError


def check_inputs(data, left, right, threshold, outputs):
    if not isinstance(data, pl.DataFrame):
        raise GmlError("EXPECTED_TABLE", "请接入包含两列文本的表格。", port="data")
    for field, name, label in (
        ("left_column", left, "第一列文本"),
        ("right_column", right, "第二列文本"),
    ):
        if not isinstance(name, str) or not name or name not in data:
            raise GmlError(
                "INVALID_TEXT_COLUMN", f"请从输入表中选择「{label}」。", field=field
            )
        if data[name].dtype != pl.String:
            raise GmlError(
                "INVALID_TEXT_COLUMN",
                f"「{name}」不是文本列。请选择保存文字的列。",
                field=field,
            )
    if left == right:
        raise GmlError(
            "DUPLICATE_INPUT_COLUMN", "请选择两个不同的文本列。", field="right_column"
        )
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise GmlError(
            "INVALID_THRESHOLD",
            "匹配阈值须为 0 到 1 之间的数，包含 0 和 1。",
            field="threshold",
        )
    for name in outputs:
        if name in data:
            raise GmlError(
                "DUPLICATE_COLUMN",
                f"输入表中已有「{name}」列。请先用「选列与改名」修改列名。",
                port="data",
            )


def check_text(value, name, row):
    if not value:
        raise GmlError(
            "INVALID_TEXT",
            f"请补齐「{name}」第 {row} 行的文本，不能只填空白。",
            port="data",
        )
