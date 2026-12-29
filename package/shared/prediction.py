"""按训练时的特征顺序预测，保留输入表的行序和编号。"""

import polars as pl

from ._error import prediction as checks
from .ml.tasks import quantile_column


def predict_rows(data: pl.DataFrame, model, *, id_column="") -> pl.DataFrame:
    model = checks.check_inputs(data, model, id_column)
    estimator = model.model
    # 部分分类器只给出类别，SVC 等模型还会随参数改变概率预测能力。
    proba = getattr(estimator, "predict_proba", None)
    labels = (
        estimator.classes_ if model.task == "classification" and callable(proba) else ()
    )
    levels = estimator.quantiles if model.task == "quantile" else ()
    checks.check_output(data.height, labels, id_column, levels)

    if id_column:
        ids = data[id_column]
    elif hasattr(data, "row_ids"):
        ids = data.row_ids
    else:
        ids = pl.int_range(1, data.height + 1, eager=True)

    with checks.predicting():
        x = model.prediction_features(data)
        columns = {id_column or "原行号": ids}
        values = estimator.predict(x)
        if levels:
            for index, level in enumerate(levels):
                columns[quantile_column(level)] = values[:, index]
            result = pl.DataFrame(columns)
            result.task, result.quantiles = model.task, levels
            return result
        columns["预测值"] = values
        if len(labels):
            probabilities = proba(x)
            for index, label in enumerate(labels):
                columns[f"概率_{label}"] = probabilities[:, index]
        return pl.DataFrame(columns)


def validation_rows(model) -> pl.DataFrame:
    """只有验证表含有目标时，才加入实际值。"""
    prepared = model.prepared
    checks.check_validation(prepared)
    other = prepared.other
    result = predict_rows(other, model)
    if prepared.target in other.columns:
        result.insert_column(1, other[prepared.target].alias("实际值"))
    result.task = model.task
    return result
