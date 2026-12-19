"""把工作流 JSON 的读取和编码问题转换为可定位的提示。"""

import json
import math
from contextlib import contextmanager

from .base import GmlError


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise GmlError(
                "JSON_DUPLICATE_FIELD",
                f"JSON 中字段 {key} 重复，请只保留一个。",
                field=key,
            )
        result[key] = value
    return result


def finite_float(text: str) -> float:
    # 标准库默认接受 NaN、Infinity，过大的指数也可能被读成无穷大。
    value = float(text)
    if not math.isfinite(value):
        raise GmlError("JSON_NONFINITE_NUMBER", "数字超出范围，请填写有限数字。")
    return value


@contextmanager
def reading():
    try:
        yield
    except GmlError:
        raise
    except json.JSONDecodeError as exc:
        raise GmlError(
            "JSON_SYNTAX",
            f"JSON 格式有误，请检查第 {exc.lineno} 行第 {exc.colno} 列。",
            details={"line": exc.lineno, "column": exc.colno},
        ) from exc
    except UnicodeError as exc:
        raise GmlError("JSON_ENCODING", "请使用 UTF-8 编码的 JSON。") from exc
    except RecursionError as exc:
        raise GmlError(
            "JSON_TOO_DEEP", "JSON 嵌套层数过多，请减少对象或数组的嵌套层数。"
        ) from exc
    except TypeError as exc:
        raise GmlError("JSON_INPUT_TYPE", "请传入 JSON 文本或 UTF-8 字节。") from exc
    except ValueError as exc:
        # 超过 Python 整数位数限制时，json.loads 只抛出普通 ValueError。
        raise GmlError(
            "JSON_NUMBER_TOO_LONG",
            "JSON 中的整数位数过多，请缩短数字或将编号写成字符串。",
        ) from exc


@contextmanager
def encoding():
    try:
        yield
    except RecursionError as exc:
        raise GmlError(
            "JSON_TOO_DEEP", "工作流嵌套层数过多，请减少对象或数组的嵌套层数。"
        ) from exc
    except UnicodeError as exc:
        raise GmlError(
            "JSON_ENCODING", "工作流含有无法编码为 UTF-8 的字符，请检查文本。"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise GmlError(
            "JSON_UNSUPPORTED_VALUE",
            "无法将工作流写成 JSON，请检查参数类型和循环引用。",
        ) from exc


def too_large(size, limit, largest):
    hint = f"占用最多的是拼图「{largest}」。" if largest else ""
    raise GmlError(
        "WORKFLOW_TOO_LARGE",
        f"工作流超过 {limit // 1024} KiB。{hint}请减少所选列或拼图数量。",
        node_id=largest,
        details={"sizeBytes": size, "limitBytes": limit},
    )
