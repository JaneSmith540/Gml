"""把列转换成算法需要的输入，提前检查可能急剧增长的输出规模。"""

from package.shared._error import operation as checks, prepare
from package.shared._error.parameters import check_integer

from .encoding import ENCODING, encode
from .estimators import construct
from .features import feature_table


def _size(width, rows):
    checks.require(width <= 10_000, "特征不能超过 1 万列，请减小参数或减少输入列数。")
    prepare.check_size(width, rows, port="data")


def _check_expansion(model, method, rows, width):
    if method in {"PolynomialFeatures", "PolynomialCountSketch", "SplineTransformer"}:
        check_integer("kwargs.degree", model.degree, "次数", 1, 20)
    if method == "SplineTransformer":
        check_integer("kwargs.n_knots", model.n_knots, "结点数", 2, 1000)
        _size((model.n_knots + model.degree) * width, rows)
    elif method == "KBinsDiscretizer":
        bins = (
            model.n_bins if isinstance(model.n_bins, list) else [model.n_bins] * width
        )
        for count in bins:
            check_integer("kwargs.n_bins", count, "分箱数", 2, 10000)
        if model.encode == "onehot-dense":
            _size(sum(bins), rows)
    elif method == "RandomTreesEmbedding":
        checks.require(
            model.sparse_output,
            "请保留稀疏输出，展开前需要检查特征数。",
            "kwargs.sparse_output",
        )
        check_integer("kwargs.n_estimators", model.n_estimators, "树的数量", 1, 1000)
        prepare.check_size(model.n_estimators, rows, port="data")
    elif method == "AdditiveChi2Sampler":
        check_integer("kwargs.sample_steps", model.sample_steps, "采样步数", 1, 100)
        _size((2 * model.sample_steps - 1) * width, rows)
    if hasattr(model, "n_components"):
        count = model.n_components
        check_integer("kwargs.n_components", count, "输出维数", 1, 10000)
        _size(count, max(rows, width))
        if method == "PolynomialCountSketch":
            prepare.check_size(count * model.degree, max(rows, width), port="data")
        if method == "Nystroem":
            prepare.check_size(count, count, port="data")
        if method == "BernoulliRBM":
            check_integer("kwargs.batch_size", model.batch_size, "批量大小", 1, 100000)
            prepare.check_size(count, model.batch_size, port="data")


def _function(params):
    import numpy as np

    functions = {"log1p": np.log1p, "sqrt": np.sqrt, "square": np.square, "abs": np.abs}
    name = params["func"]
    checks.require(
        isinstance(name, str) and name in functions and len(params) == 1,
        "函数变换只接受 func，请填写 log1p、sqrt、square 或 abs。",
        "kwargs.func",
    )
    return construct("FunctionTransformer", {"func": functions[name]})


def transform(data, target, names, method, params):
    import numpy as np

    if method in ENCODING:
        return encode(data, target, names, method, params)
    x = data.select(names).to_numpy().astype(float)
    if method in {"SimpleImputer", "KNNImputer", "MissingIndicator"}:
        checks.input_table(not np.isinf(x).any(), "请移除无穷值。")
    else:
        checks.input_table(np.isfinite(x).all(), "请先填补空值并移除无穷值。")
    if method == "BernoulliRBM":
        checks.input_table(x.min() >= 0 and x.max() <= 1, "请将特征缩放到 0 至 1。")
    if method == "KernelCenterer":
        _size(data.height, data.height)
        x = x @ x.T
    model = (
        _function(params)
        if method == "FunctionTransformer"
        else construct(method, params)
    )
    _check_expansion(model, method, *x.shape)
    if method == "PolynomialFeatures":
        model.fit(x)
        _size(model.n_output_features_, data.height)
        values = model.transform(x)
    else:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            values = model.fit_transform(x)
    if method in {"FunctionTransformer", "TfidfTransformer"}:
        columns = names
    elif method == "KernelCenterer" or not hasattr(model, "get_feature_names_out"):
        columns = None
    else:
        columns = model.get_feature_names_out(names)
    return feature_table(data, target, values, columns, prefix=method)
