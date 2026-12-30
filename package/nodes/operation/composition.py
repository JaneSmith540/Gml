"""组合名称只查内置转换器和模型。参数搜索返回交叉验证结果，不导出模型。"""

import json

import polars as pl

from package.shared._error import operation as checks, prepare
from package.shared._error.parameters import check_integer

from .estimators import base_estimator, construct
from .features import feature_table

_STEPS = {
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "Normalizer",
    "Binarizer",
    "PCA",
}
_LISTS = {
    "ColumnTransformer": "transformers",
    "Pipeline": "steps",
    "FeatureUnion": "transformer_list",
}


def _step(config, names=None):
    if isinstance(config, str):
        config = {"method": config}
    allowed = {"method", "kwargs"}
    if names is not None:
        allowed.add("columns")
    checks.require(
        isinstance(config, dict) and set(config) <= allowed, "请按示例填写转换步骤。"
    )
    name = config.get("method")
    checks.require(
        isinstance(name, str) and name in _STEPS, "请从支持的内置转换器中选择。"
    )
    kwargs = config.get("kwargs", {})
    checks.require(isinstance(kwargs, dict), "请用 JSON 对象设置子步骤参数。")
    model = construct(name, kwargs.copy())
    if names is None:
        return model
    columns = config.get("columns", names)
    checks.require(
        isinstance(columns, list) and columns and all(col in names for col in columns),
        "每个转换器的 columns 都要填写可用特征列名，不能包含目标列和忽略的列。",
        "kwargs.transformers",
    )
    return model, [names.index(col) for col in columns]


def _transforms(method, names, params, x):
    if method == "FrozenEstimator":
        base = _step(params["estimator"]).fit(x)
        model = construct(method, {**params, "estimator": base})
        return model.fit(x, None).transform(x), base.get_feature_names_out(names)
    key = _LISTS[method]
    entries = params[key]
    checks.require(
        isinstance(entries, list) and 1 <= len(entries) <= 16,
        "请选择 1 到 16 个转换步骤。",
        f"kwargs.{key}",
    )
    steps = []
    width = 0
    for i, config in enumerate(entries):
        label = f"step{i + 1}"
        if method == "ColumnTransformer":
            transformer, columns = _step(config, names)
            steps.append((label, transformer, columns))
            width += len(columns)
        else:
            steps.append((label, _step(config)))
            width += len(names)
    if method == "ColumnTransformer":
        remainder = params.get("remainder", "drop")
        checks.require(
            remainder in ("drop", "passthrough"),
            "remainder 请选择 drop 或 passthrough。",
            "kwargs.remainder",
        )
        if remainder == "passthrough":
            width += len(set(range(len(names))).difference(*(c for _, _, c in steps)))
    prepare.check_size(
        len(names) if method == "Pipeline" else width, len(x), port="data"
    )
    model = construct(method, {**params, key: steps})
    return model.fit_transform(x), model.get_feature_names_out(names)


def _search(method, params, x, y):
    model = base_estimator(params)
    random = method == "RandomizedSearchCV"
    key = "param_distributions" if random else "param_grid"
    grid = params[key]
    checks.require(
        isinstance(grid, dict) and grid, "请用 JSON 对象填写候选参数。", f"kwargs.{key}"
    )
    count = 1
    for name, values in grid.items():
        checks.require(
            name in model.get_params(deep=False)
            and name not in {"n_jobs", "memory"}
            and isinstance(values, list)
            and values,
            f"请核对基础模型参数「{name}」，并提供一组候选值。",
            f"kwargs.{key}",
        )
        count *= len(values)
    checks.require(count <= 256, "请将候选组合数减少到 256 以内。", f"kwargs.{key}")
    check_integer("kwargs.cv", params["cv"], "折数", 2, min(20, len(x)))
    if random:
        check_integer("kwargs.n_iter", params["n_iter"], "抽样次数", 1, count)
    checks.require(
        isinstance(params.get("scoring"), (str, type(None))),
        "请指定单个评分名称。",
        "kwargs.scoring",
    )
    checks.require(
        "pre_dispatch" not in params,
        "搜索不接受自定义任务调度表达式。",
        "kwargs.pre_dispatch",
    )
    params.setdefault("error_score", "raise")
    params.setdefault("refit", False)
    results = construct(method, {**params, "estimator": model}).fit(x, y).cv_results_
    return pl.DataFrame(
        {
            "排名": results["rank_test_score"],
            "参数": [
                json.dumps(p, ensure_ascii=False, sort_keys=True)
                for p in results["params"]
            ],
            "平均分": results["mean_test_score"],
            "标准差": results["std_test_score"],
        }
    ).sort("排名", maintain_order=True)


def compose(data, target, names, method, params, x):
    if method in {"GridSearchCV", "RandomizedSearchCV"}:
        return _search(method, params, x, data[target].to_numpy())
    values, columns = _transforms(method, names, params, x)
    return feature_table(data, target, values, columns)
