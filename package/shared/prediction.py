"""按训练时的特征顺序预测，保留输入表的行序和编号。"""

import polars as pl

from ._error import prediction as checks
from ._error.train import labeled_rows
from .ml.tasks import (
    MULTI_TARGET_TASKS,
    actual_label_column,
    predicted_label_column,
    probability_label_column,
    quantile_column,
)


def _positive_probabilities(estimator, x):
    """每个标签仅取值为 1 的概率。逐列二分类器已直接返回这组概率。"""
    probabilities = estimator.predict_proba(x)
    if not isinstance(probabilities, list):
        return probabilities.T
    # 多输出树模型逐列返回概率矩阵。某一折未见过 1 时，空列求和为 0。
    return [
        values[:, classes == 1].sum(axis=1)
        for values, classes in zip(probabilities, estimator.classes_, strict=True)
    ]


def predict_rows(data: pl.DataFrame, model, *, id_column="") -> pl.DataFrame:
    model = checks.check_inputs(data, model, id_column)
    if model.task == "forecasting":
        return model.model.forecast(data, id_column=id_column)
    estimator = model.model
    # 部分分类器只给出类别，SVC 等模型还会随参数改变概率预测能力。
    proba = getattr(estimator, "predict_proba", None)
    classes = (
        estimator.classes_ if model.task == "classification" and callable(proba) else ()
    )
    levels = estimator.quantiles if model.task == "quantile" else ()
    targets = (
        tuple(model.preprocessor.target) if model.task in MULTI_TARGET_TASKS else ()
    )
    checks.check_output(
        data.height, classes, id_column, levels, targets, task=model.task
    )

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
        if targets:
            for name, predicted in zip(targets, values.T, strict=True):
                columns[predicted_label_column(name)] = predicted
            if model.task == "multilabel":
                probabilities = _positive_probabilities(estimator, x)
                for name, probability in zip(targets, probabilities, strict=True):
                    columns[probability_label_column(name)] = probability
            result = pl.DataFrame(columns)
            result.task, result.labels = model.task, targets
            return result
        if levels:
            for index, level in enumerate(levels):
                columns[quantile_column(level)] = values[:, index]
            result = pl.DataFrame(columns)
            result.task, result.quantiles = model.task, levels
            return result
        columns["预测值"] = values
        if len(classes):
            probabilities = proba(x)
            for index, label in enumerate(classes):
                columns[f"概率_{label}"] = probabilities[:, index]
        return pl.DataFrame(columns)


def validation_rows(model) -> pl.DataFrame:
    """只有验证表含有目标时，才加入实际值。"""
    prepared = model.prepared
    if model.task == "forecasting":
        return model.model.forecast(prepared.other, validation=True)
    checks.check_validation(prepared)
    other = prepared.other
    target = prepared.target
    if model.task in MULTI_TARGET_TASKS:
        has_labels = checks.check_validation_labels(other, target, model.task)
        result = predict_rows(other, model)
        if has_labels:
            for index, name in enumerate(target, start=1):
                result.insert_column(
                    index, other[name].alias(actual_label_column(name))
                )
        return result
    result = predict_rows(other, model)
    if target in other.columns:
        result.insert_column(1, other[target].alias("实际值"))
        labeled = labeled_rows(type(model.model).__name__, other[target])
        if labeled is not None:
            result = result.filter(labeled)
    result.task = model.task
    return result
