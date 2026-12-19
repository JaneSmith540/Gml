"""核对列名对，在执行前指出缺失的输入列和重复的输出列。"""

import polars as pl

from .base import GmlError


def check_selection(data, columns):
    if not isinstance(data, pl.DataFrame) or not data.width:
        raise GmlError("EXPECTED_TABLE", "请接入至少有一列的数据表。", port="data")
    if not isinstance(columns, dict) or columns.keys() - {"pairs"}:
        raise GmlError(
            "INVALID_SELECTION",
            '请按 {"pairs": [["原列名", "新列名"]]} 填写要保留的列。',
            field="columns",
        )
    if not columns:
        return
    pairs = columns["pairs"]
    if not isinstance(pairs, list) or not pairs:
        raise GmlError(
            "INVALID_SELECTION", "请在 pairs 中至少保留一列。", field="columns"
        )
    available, used = set(data.columns), set()
    for index, pair in enumerate(pairs, 1):
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(name, str) and name.strip() for name in pair)
        ):
            raise GmlError(
                "INVALID_SELECTION",
                f"请在第 {index} 项填写原列名和新列名，名称不能为空。",
                field="columns",
            )
        source, name = pair
        if source not in available:
            raise GmlError(
                "MISSING_COLUMNS",
                f"输入表缺少列「{source}」，请检查第 {index} 项的原列名。",
                field="columns",
                details={"missing": [source]},
            )
        if name in used:
            raise GmlError(
                "DUPLICATE_COLUMN",
                f"输出列名「{name}」重复，请修改第 {index} 项的新列名。",
                field="columns",
            )
        used.add(name)
