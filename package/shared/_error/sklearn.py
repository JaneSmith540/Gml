"""校验数据集函数的参数，保留原始异常供开发者排查。"""

import json
import math
from contextlib import contextmanager
from difflib import get_close_matches

from .base import GmlError


def json_default(value):
    """签名中无法写进 JSON 的默认值只显示原文。"""
    try:
        return {"default": json.loads(json.dumps(value, allow_nan=False))}
    except (TypeError, ValueError):
        return {}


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


def _check_openml(kwargs):
    source = kwargs.get("name")
    if (source is not None) == (kwargs.get("data_id") is not None):
        raise GmlError(
            "OPENML_SOURCE_REQUIRED",
            "请在 fetch_openml 的 name 和 data_id 中二选一，填写数据集名称或编号。",
            field="kwargs",
        )
    if source is not None and (
        not isinstance(source, str)
        or not source.strip()
        or any(char in source for char in "/\\:")
        or source.strip() in {".", ".."}
    ):
        raise GmlError(
            "INVALID_OPENML_NAME",
            "请在 fetch_openml 的 name 中填写数据集名称，不能填写路径。",
            field="kwargs.name",
        )


def check_arguments(name, kwargs, functions):
    """以实际展示给用户的函数签名为准，调用前检查必填项和拼写。"""
    if not isinstance(name, str) or name not in functions:
        raise GmlError(
            "UNKNOWN_DATASET",
            "请选择 sklearn 数据集列表中的表格函数。",
            field="dataset",
        )
    if not isinstance(kwargs, dict) or not _literal(kwargs):
        raise GmlError(
            "INVALID_DATASET_ARGUMENTS",
            f"{name} 的 kwargs 需要 JSON 对象，嵌套至多 12 层且数字必须有限。",
            field="kwargs",
        )
    fields = functions[name]["parameters"]
    allowed = {p["name"] for p in fields}
    extra = sorted(kwargs.keys() - allowed)
    if extra:
        match = get_close_matches(extra[0], sorted(allowed), n=1)
        hint = (
            f"你想填写的是 {match[0]} 吗？" if match else "请对照函数签名修改参数名。"
        )
        raise GmlError(
            "UNKNOWN_DATASET_ARGUMENT",
            f"{name} 不支持参数 {', '.join(extra)}。{hint}",
            field=f"kwargs.{extra[0]}",
        )
    missing = [
        p["name"] for p in fields if p["required"] and kwargs.get(p["name"]) is None
    ]
    if missing:
        raise GmlError(
            "MISSING_DATASET_ARGUMENT",
            f"请为 {name} 填写必需参数 {', '.join(missing)}。",
            field=f"kwargs.{missing[0]}",
        )
    if name == "fetch_openml":
        _check_openml(kwargs)
    if name == "make_sparse_uncorrelated" and "n_features" in kwargs:
        count = kwargs["n_features"]
        if type(count) is not int or count < 4:
            raise GmlError(
                "INSUFFICIENT_DATASET_FEATURES",
                f"{name} 用前 4 个特征计算目标值。请把 n_features 设为至少 4 的整数。",
                field="kwargs.n_features",
                details={"minimum": 4},
            )


@contextmanager
def dataset_call(name):
    """不把下载地址、系统路径和底层异常文本放进用户提示。"""
    try:
        yield
    except OSError as exc:
        raise GmlError(
            "DATASET_UNAVAILABLE",
            f"无法获取 {name} 的数据。请检查网络连接和 sklearn 缓存目录的读写权限。",
            field="dataset",
        ) from exc
    except (ValueError, TypeError, OverflowError, IndexError) as exc:
        raise GmlError(
            "DATASET_CALL_FAILED",
            f"{name} 无法生成数据表。请对照函数签名检查参数类型、取值范围和参数组合。",
            field="kwargs",
        ) from exc
