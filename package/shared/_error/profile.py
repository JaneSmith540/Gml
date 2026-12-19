"""检查列概览的输入。"""

import polars as pl

from .base import GmlError


def check_table(data):
    if not isinstance(data, pl.DataFrame) or not data.width:
        raise GmlError("EXPECTED_TABLE", "请接入至少有一列的数据表。", port="data")
