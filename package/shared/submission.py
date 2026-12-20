"""核对提交表。模板提供行列顺序和编号，所有输出值均来自提交表。"""

import polars as pl

from ._error import submission as checks
from .rows import changed_columns


def _ids(frame, name, port):
    values = frame.get_column(name)
    checks.check_values(values, port, is_id=True)
    # 使用编号的原始文本匹配，不能让 007 与 7 互相替代。
    keys = values.alias("key").cast(pl.String).alias(name)
    checks.check_unique(keys, port)
    return keys


def _order(ids, expected):
    if ids.equals(expected):
        return None
    # 两表的行数已相同，编号各自唯一，模板中的每个编号都匹配即可。
    positions = pl.DataFrame({"key": ids}).with_row_index("position")
    order = pl.DataFrame({"key": expected}).join(
        positions, on="key", how="left", maintain_order="left"
    )["position"]
    checks.check_match(order, ids.name)
    return order


def check_submission(
    data: pl.DataFrame,
    template: pl.DataFrame | None = None,
    *,
    id_column="",
    probability_columns=(),
) -> pl.DataFrame:
    """核对列名与数值。未指定编号时保留输入行序。"""
    checks.check_table(data, "data", id_column)
    if template is not None:
        checks.check_table(template, "template", id_column)
        checks.check_template(data, template)

    if isinstance(probability_columns, str):
        names = probability_columns.replace("，", ",").split(",")
        probability_columns = [name.strip() for name in names if name.strip()]
    checks.check_probabilities(data, probability_columns, id_column)
    probabilities = set(probability_columns)
    order = None
    if id_column:
        ids = _ids(data, id_column, "data")
        if template is not None:
            order = _order(ids, _ids(template, id_column, "template"))

    for column in data.iter_columns():
        if not id_column or column.name != id_column:
            checks.check_values(
                column, "data", probability=column.name in probabilities
            )

    if template is None or (order is None and data.columns == template.columns):
        return data
    columns = [data.get_column(name) for name in template.columns]
    if order is not None:
        columns = [
            column.alias("value").gather(order).alias(column.name) for column in columns
        ]
    result = changed_columns(data, columns)
    if order is not None and hasattr(result, "row_ids"):
        result.row_ids = result.row_ids.gather(order)
    return result
