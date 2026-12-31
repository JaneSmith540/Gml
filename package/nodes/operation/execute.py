"""按固定目录选择 sklearn 类。输入表只用于当前操作，不保存可复用的拟合状态。"""

import polars as pl

from package.shared._error import operation as checks, prepare
from package.shared._error.node import importing_sklearn
from package.shared._error.parameters import check_integer
from package.shared.rows import changed_columns

from .composition import compose
from .estimators import construct
from .features import features
from .registry import OPERATIONS
from .transform import transform


def _append(data, target, **columns):
    overlap = columns.keys() & set(data.columns)
    checks.input_table(
        not overlap, f"请先重命名输入表里的同名列「{'、'.join(sorted(overlap))}」。"
    )
    result = changed_columns(
        data, data.with_columns(pl.Series(k, v) for k, v in columns.items())
    )
    result.target = target
    return result


def _ids(data):
    if hasattr(data, "row_ids"):
        return data.row_ids.to_numpy()
    import numpy as np

    return np.arange(1, data.height + 1)


def _neighbors(data, model, x, method):
    if method == "NearestNeighbors":
        graph = model.fit(x).kneighbors_graph(mode="distance")
    else:
        graph = model.fit_transform(x)
    edges = graph.tocoo()
    mask = edges.row != edges.col
    prepare.check_size(3, int(mask.sum()), port="data")
    ids = _ids(data)
    value = "连接" if getattr(model, "mode", None) == "connectivity" else "距离"
    return pl.DataFrame(
        {
            "原行号": ids[edges.row[mask]],
            "近邻行号": ids[edges.col[mask]],
            value: edges.data[mask],
        }
    )


def _analyze(data, target, names, method, task, params, x):
    if method in {
        "AffinityPropagation",
        "AgglomerativeClustering",
        "DBSCAN",
        "HDBSCAN",
        "SpectralClustering",
        "RadiusNeighborsTransformer",
    }:
        prepare.check_size(data.height, data.height, port="data")
    if task == "covariance" or method in {
        "EllipticEnvelope",
        "GaussianMixture",
        "BayesianGaussianMixture",
    }:
        prepare.check_size(len(names), len(names), port="data")
    model = construct(method, params)
    if method in {"GaussianMixture", "BayesianGaussianMixture"}:
        check_integer(
            "kwargs.n_components", model.n_components, "成分数", 1, data.height
        )
        prepare.check_size(model.n_components, data.height, port="data")
        if model.covariance_type == "full":
            prepare.check_size(model.n_components * len(names), len(names), port="data")
    if task == "neighbors":
        if method != "RadiusNeighborsTransformer":
            check_integer(
                "kwargs.n_neighbors", model.n_neighbors, "近邻数", 1, data.height - 1
            )
            prepare.check_size(3 * model.n_neighbors, data.height, port="data")
        return _neighbors(data, model, x, method)
    if task == "covariance":
        matrix = model.fit(x).covariance_
        header = "特征"
        while header in names:
            header += "_"
        return pl.DataFrame(matrix, schema=names, orient="row").insert_column(
            0, pl.Series(header, names)
        )
    if task == "density_estimation":
        scores = model.fit(x).score_samples(x)
        if method == "KernelDensity":
            return _append(data, target, 对数密度=scores)
        return _append(data, target, 对数密度=scores, 成分编号=model.predict(x))
    if task == "anomaly_detection":
        if method == "LocalOutlierFactor":
            checks.require(
                not model.novelty,
                "当前表只支持异常检测，请关闭 novelty。",
                "kwargs.novelty",
            )
            labels = model.fit_predict(x)
            scores = model.offset_ - model.negative_outlier_factor_
        else:
            labels = model.fit(x).predict(x)
            scores = -model.decision_function(x)
        return _append(data, target, 是否异常=labels == -1, 异常分数=scores)
    if method in {"SpectralBiclustering", "SpectralCoclustering"}:
        model.fit(x)
        return pl.DataFrame(
            {
                "维度": ["行"] * data.height + ["列"] * len(names),
                "条目": list(map(str, _ids(data))) + names,
                "簇编号": model.row_labels_.tolist() + model.column_labels_.tolist(),
            }
        )
    return _append(data, target, 簇编号=model.fit_predict(x))


def sklearn_operation(data, *, method="KMeans", target="", exclude="", kwargs=None):
    """用当前表拟合并计算所选算法，目标列和忽略列不进入特征。"""
    checks.require(
        isinstance(method, str) and method in OPERATIONS,
        "请从算法列表中选择一种算法。",
        "method",
    )
    spec = OPERATIONS[method]
    checks.input_table(
        isinstance(data, pl.DataFrame) and data.height, "请接入有数据行的表格。"
    )
    target, names = prepare.feature_names(data, target, exclude, None)
    checks.require(isinstance(target, str), "算法处理只接受一个目标列。", "target")
    if spec["target"]:
        checks.require(
            target and not data[target].null_count(),
            "请指定没有缺失值的目标列。",
            "target",
        )
    prepare.check_size(len(names), data.height, port="data")
    params = {**spec["defaults"], **checks.options(kwargs)}
    with importing_sklearn(), checks.running(method, spec["inputs"]):
        # 在 Polars 转换前导入 NumPy，缺少可选依赖时由工作台给出安装提示。
        import numpy as np

        if spec["task"] == "preprocessing":
            return transform(data, target, names, method, params)
        x = data.select(names).to_numpy().astype(np.float64)
        checks.check_numeric_input(x, names, method)
        if spec["task"] == "composition":
            return compose(data, target, names, method, params, x)
        if spec["task"] in {"reduction", "selection"}:
            return features(data, target, names, method, spec, params, x)
        return _analyze(data, target, names, method, spec["task"], params, x)
