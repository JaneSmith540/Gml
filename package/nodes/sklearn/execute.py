"""只在运行拼图时调用用户所选的 sklearn 函数。"""

from package.shared._error.sklearn import check_arguments, dataset_call

from .definition import DATASETS, FUNCTIONS
from .table import as_table


def _arguments(name, kwargs):
    check_arguments(name, kwargs, FUNCTIONS)
    # JSON 只支持数组，部分 sklearn 参数要求元组。
    pairs = {"shape", "center_box", "remove"}
    if name in {"make_moons", "make_circles"}:
        pairs.add("n_samples")
    return {
        k: tuple(v) if k in pairs and isinstance(v, list) else v
        for k, v in kwargs.items()
    }


def sklearn_dataset(*, dataset="load_iris", kwargs=None):
    """按原函数参数取数，返回一行一个样本的 Polars 表格。"""
    params = _arguments(dataset, {} if kwargs is None else kwargs)
    with dataset_call(dataset):
        value = DATASETS[dataset](**params)
        if dataset == "make_sparse_coded_signal":
            # 单个样本和单个特征都可能被压缩为一维。按原参数恢复行数。
            value = next(iter(value)).reshape(params["n_samples"], -1)
    return as_table(value)
