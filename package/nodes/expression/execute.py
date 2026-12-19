"""将列运算和统计结果统一为可继续接线的数据表。"""

import polars as pl

from package.shared._error.expression import calculating
from package.shared.expressions import calculate
from package.shared.rows import changed_columns


def expression(data: pl.DataFrame, *, expression: str = "df") -> pl.DataFrame:
    """逐行结果保留原行号。汇总结果与原表的单行没有对应关系。"""
    with calculating(data, expression):
        if expression.strip() == "df":
            result = data.clone()
            if hasattr(data, "task"):
                result.task = data.task
            return result
        name, value = calculate(data, expression)
        if name is not None:
            column = value if isinstance(value, pl.Series) else pl.lit(value)
            frame = data.with_columns(column.alias(name))
        elif isinstance(value, pl.Series):
            frame = value.to_frame()
        else:
            return pl.DataFrame({"结果": [value]})

        return changed_columns(data, frame)
