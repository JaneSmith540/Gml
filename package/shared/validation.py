"""按已接入的数据选择验证方式，按需生成逐行预测。"""

from dataclasses import replace

import polars as pl

from ._error.train import labeled_rows
from ._error.validation import building_plan, checking_fold
from .folds import FoldSource, make_folds
from .ml.tasks import MULTI_TARGET_TASKS
from .prediction import validation_rows
from .rows import take_rows


def _paired_source(data, other):
    """只有同一次划分的两个完整出口按原顺序接入时，才重放全部折。"""
    source = getattr(data, "fold_source", None)
    if (
        source is not None
        and source is getattr(other, "fold_source", None)
        and data.fold_side == "first"
        and other.fold_side == "second"
    ):
        return source
    return None


def _single_table(model):
    data = model.prepared.data
    labels = data[model.prepared.target] if model.task == "classification" else None
    previous = getattr(data, "fold_source", None)
    method = previous.plan.method if previous is not None else "kfold"
    labeled = None
    if labels is not None and method == "kfold":
        labeled = labeled_rows(type(model.model).__name__, labels)
        if labeled is not None:
            labels = labels.filter(labeled)
    with building_plan():
        plan = make_folds(
            len(labels) if labels is not None else data.height,
            method=method,
            folds=model.oof_folds,
            seed=model.seed,
            stratify=labels.to_numpy() if labels is not None else None,
        )
    if labeled is not None:
        # 未标注行不作为单独的类别参与分层，折号 0 让每一折都能用它们训练。
        import numpy as np

        membership = np.zeros(data.height, dtype=plan.membership.dtype)
        membership[labeled.to_numpy()] = plan.membership
        membership.setflags(write=False)
        plan = replace(plan, membership=membership)
    # 全表模型未留出验证行，所有折都必须重新拟合。
    return FoldSource(data, plan, current=0)


def _fold_rows(model, source, number):
    if number != source.current:
        columns = model.prepared.data.columns
        first, second = (
            take_rows(source.data, ids, columns=columns)
            for ids in source.plan.indices(number)
        )
        model = model.refit(first, second)
    rows = validation_rows(model)
    return rows.with_columns(pl.lit(number).alias("折号"))


def predictions(model) -> pl.DataFrame:
    prepared = model.prepared
    if prepared.other is None and model.task == "forecasting":
        # 单张历史表直接外推，不把未来预测变成折外验证。
        return validation_rows(model)
    if prepared.other is None:
        source = _single_table(model)
    else:
        source = _paired_source(prepared.data, prepared.other)
        if source is None:
            return validation_rows(model)

    results = []
    for number in range(1, source.plan.folds + 1):
        with checking_fold(number):
            results.append(_fold_rows(model, source, number))
    table = pl.concat(results, how="diagonal_relaxed").sort("原行号")
    # 早期时间窗口可能还没有出现后面的类别。
    if model.task == "classification":
        table = table.with_columns(pl.col("^概率_.*$").fill_null(0.0))
    elif model.task == "forecasting":
        table.time_column = model.model.time_column
        table.series_column = model.model.series_column
    elif model.task == "quantile":
        table.quantiles = model.model.quantiles
    elif model.task in MULTI_TARGET_TASKS:
        table.labels = tuple(prepared.target)
    table.task = model.task
    return table
