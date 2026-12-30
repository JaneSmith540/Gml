"""检查列概览的输入。"""

import polars as pl

from .base import GmlError


def check_metrics(metrics, available):
    if (
        not isinstance(metrics, list)
        or not metrics
        or any(not isinstance(key, str) or key not in available for key in metrics)
        or len(set(metrics)) != len(metrics)
    ):
        raise GmlError(
            "INVALID_PROFILE_METRICS",
            "请至少选择一项有效的列统计指标。",
            field="metrics",
        )


def check_table(data):
    if not isinstance(data, pl.DataFrame) or not data.width:
        raise GmlError("EXPECTED_TABLE", "请接入至少有一列的数据表。", port="data")
