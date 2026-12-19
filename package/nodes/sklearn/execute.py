"""只在运行拼图时调用用户所选的 sklearn 函数。"""

import math

from .definition import DATASETS, FUNCTIONS
from .table import as_table


def _literal(value, depth=0):
    if depth > 12:
        return False
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_literal(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and _literal(v, depth + 1) for k, v in value.items()
        )
    return False


def _arguments(name, kwargs):
    if not isinstance(name, str) or name not in DATASETS:
        raise ValueError("请选择已开放的 sklearn.datasets 表格函数")
    if not isinstance(kwargs, dict) or not _literal(kwargs):
        raise ValueError(
            f"{name} 的 kwargs 需要 JSON 对象，嵌套至多 12 层且数字必须有限"
        )

    fields = FUNCTIONS[name]["parameters"]
    extra = kwargs.keys() - {p["name"] for p in fields}
    if extra:
        raise ValueError(f"{name} 不支持参数 {', '.join(sorted(extra))}")
    missing = [
        p["name"] for p in fields if p["required"] and kwargs.get(p["name"]) is None
    ]
    if missing:
        raise ValueError(f"{name} 还需要填写 {', '.join(missing)}")
    if name == "fetch_openml":
        source = kwargs.get("name")
        if (source is not None) == (kwargs.get("data_id") is not None):
            raise ValueError("fetch_openml 需要填写 name 或 data_id，二选一")
        if source is not None and (
            not isinstance(source, str)
            or not source.strip()
            or any(char in source for char in "/\\:")
            or source.strip() in {".", ".."}
        ):
            raise ValueError("fetch_openml 的 name 请填写数据集名称，不能填写路径。")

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
    try:
        value = DATASETS[dataset](**params)
    except OSError as exc:
        raise ValueError(
            f"{dataset} 获取失败，请检查网络和 sklearn 缓存设置。{exc}"
        ) from exc
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"请检查 {dataset} 的参数。{exc}") from exc
    if dataset == "make_sparse_coded_signal":
        # 单个样本和单个特征都可能被压缩为一维。按原参数恢复行数。
        value = next(iter(value)).reshape(params["n_samples"], -1)
    return as_table(value)
