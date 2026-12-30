"""列统计预览、概览表和旧工作流共用相同的统计口径。"""

import polars as pl

from ._error.profile import check_metrics, check_table

METRICS = {
    "类型": pl.String,
    "空值数": pl.UInt64,
    "空值比例": pl.Float64,
    "唯一值数": pl.UInt64,
    "最小值": pl.Float64,
    "平均值": pl.Float64,
    "最大值": pl.Float64,
}
EXTRA = {"中位数": pl.Float64, "标准差": pl.Float64}


def summarize(column, metrics):
    # 先换成固定名称，避免把形如 ^...$ 的列名解释成正则表达式。
    values = column.alias("value").drop_nulls()
    if values.dtype.is_float():
        values = values.drop_nans()
    missing = len(column) - len(values)
    info = {
        "类型": str(column.dtype),
        "空值数": missing,
        "空值比例": missing / len(column) if len(column) else None,
    }
    if "唯一值数" in metrics and values.dtype != pl.Object:
        info["唯一值数"] = values.n_unique()
    if values.dtype.is_numeric():
        for label, calculate in (
            ("最小值", values.min),
            ("平均值", values.mean),
            ("最大值", values.max),
            ("中位数", values.median),
            ("标准差", values.std),
        ):
            if label in metrics:
                info[label] = calculate()
    return values, info


def overview(data, names=None, metrics=None):
    check_table(data)
    schema = {**METRICS, **EXTRA}
    if names is None:
        names = data.columns
    if metrics is None:
        metrics = list(METRICS)
    check_metrics(metrics, schema)
    rows = []
    for name in names:
        _, stats = summarize(data[name], metrics)
        rows.append((name, *(stats.get(key) for key in metrics)))
    fields = {"列名": pl.String, **{key: schema[key] for key in metrics}}
    return pl.DataFrame(rows, schema=fields, orient="row")
