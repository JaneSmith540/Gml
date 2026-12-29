"""降维结果和入选的特征沿用输入表的行号与目标。"""

import polars as pl

from package.shared._error import operation as checks, prepare
from package.shared.rows import changed_columns

from .estimators import base_estimator, construct


def feature_table(data, target, values, columns=None, prefix="特征"):
    """稀疏结果通过大小检查后才展开为表格。"""
    from scipy.sparse import issparse

    if len(values.shape) == 1:
        values = values.reshape(-1, 1)
    rows, width = values.shape
    checks.input_table(width <= 10_000, "输出超过 1 万列，请减少转换后的特征数。")
    prepare.check_size(width + int(bool(target)), rows, port="data")
    checks.input_table(
        rows == data.height and width, "没有可用的结果列，请核对输入和算法参数。"
    )
    if issparse(values):
        values = values.toarray()
    if columns is None:
        columns = [f"{prefix}_{index + 1}" for index in range(width)]
    names = []
    used = {target}
    for column in columns:
        name = str(column)
        while name in used:
            name += "_"
        names.append(name)
        used.add(name)
    frame = pl.DataFrame(values, schema=names, orient="row")
    return _with_target(data, frame, target)


def _with_target(data, frame, target):
    if target:
        frame = frame.with_columns(data[target])
    result = changed_columns(data, frame)
    result.target = target
    return result


def _selection(data, target, names, method, params, x, y):
    if method in {"SelectFromModel", "RFE", "RFECV", "SequentialFeatureSelector"}:
        params["estimator"] = base_estimator(params)
    elif method != "VarianceThreshold":
        from sklearn.feature_selection import chi2, f_classif, f_regression

        scores = {"chi2": chi2, "f_classif": f_classif, "f_regression": f_regression}
        key = params["score_func"]
        checks.require(
            isinstance(key, str) and key in scores,
            "请选择支持的评分函数。",
            "kwargs.score_func",
        )
        params["score_func"] = scores[key]
    selected = construct(method, params).fit(x, y).get_support(indices=True)
    checks.require(len(selected), "没有特征满足条件，请放宽筛选条件。")
    return _with_target(data, data.select([names[i] for i in selected]), target)


def features(data, target, names, method, spec, params, x):
    import numpy as np

    y = data[target].to_numpy() if spec["target"] else None
    if spec["task"] == "selection":
        return _selection(data, target, names, method, params, x, y)
    rows, width = x.shape
    if method in {
        "KernelPCA",
        "ClassicalMDS",
        "MDS",
        "Isomap",
        "SpectralEmbedding",
        "LocallyLinearEmbedding",
        "TSNE",
        "NeighborhoodComponentsAnalysis",
    }:
        prepare.check_size(rows, rows, port="data")
    if method == "FeatureAgglomeration":
        prepare.check_size(width, width, port="data")
    if method == "SparseCoder":
        if params["dictionary"] == "identity":
            prepare.check_size(width, width, port="data")
            params["dictionary"] = np.eye(width)
        else:
            params["dictionary"] = np.asarray(params["dictionary"], dtype=float)
        checks.require(
            params["dictionary"].ndim == 2 and params["dictionary"].shape[1] == width,
            "字典每行的长度需要等于特征列数。",
            "kwargs.dictionary",
        )
        prepare.check_size(len(params["dictionary"]), rows, port="data")
    count = params.get("n_components")
    if isinstance(count, int):
        checks.require(count <= 10000, "输出维数不得超过 1 万。", "kwargs.n_components")
        prepare.check_size(count, max(rows, width), port="data")
    model = construct(method, params)
    if method == "PLSSVD":
        # 只取输入特征的投影，不能把目标列投影拼进特征表。
        values = model.fit(x, y).transform(x)
    else:
        values = model.fit_transform(x, y)
    return feature_table(data, target, values, prefix=method)
