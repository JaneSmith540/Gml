"""将工作流与 Python 互转时的问题定位到参数或拼图端口。"""

import ast
from contextlib import contextmanager
import math
from typing import NoReturn

from .base import GmlError


def invalid(message, *, line=None) -> NoReturn:
    if line:
        message = f"第 {line} 行，{message}"
    raise GmlError(
        "PYTHON_DRAFT",
        message,
        field="source",
        details={"line": line} if line else None,
    )


def statements(source):
    if not isinstance(source, str):
        invalid("请传入 Python 草稿文本。")
    try:
        if len(source.encode("utf-8")) > 512 * 1024:
            invalid("Python 草稿超过 512 KiB，请拆分工作流。")
        module = ast.parse(source.removeprefix("\ufeff"))
    except GmlError:
        raise
    except SyntaxError as exc:
        invalid("Python 语法有误，请检查缩进、引号和括号。", line=exc.lineno or 1)
    except (ValueError, RecursionError, OverflowError):
        invalid("无法读取 Python 草稿，请检查编码并简化嵌套。")
    if len(module.body) > 257:
        invalid("工作流最多包含 256 块拼图。", line=module.body[257].lineno)
    return module.body


def decode_id(encoded):
    try:
        return bytes.fromhex(encoded).decode("utf-8")
    except ValueError:
        invalid("无法还原拼图 ID，请检查 gml_id_ 后的编码。")


@contextmanager
def at_line(location):
    try:
        yield
    except GmlError as exc:
        line = location.get(exc.node_id) if isinstance(location, dict) else location
        if not line:
            raise
        raise GmlError(
            exc.code,
            f"第 {line} 行，{exc.message}",
            node_id=exc.node_id,
            field=exc.field,
            port=exc.port,
            details={**(exc.details or {}), "line": line},
        ) from exc


def check_literal(value, depth=0):
    if depth > 64:
        raise GmlError("PYTHON_DEPTH", "参数嵌套超过 64 层，请简化参数。")
    if type(value) is dict and all(type(k) is str for k in value):
        for item in value.values():
            check_literal(item, depth + 1)
    elif type(value) is list:
        for item in value:
            check_literal(item, depth + 1)
    elif value is None or type(value) in (bool, int, str):
        return
    elif type(value) is not float or not math.isfinite(value):
        raise GmlError(
            "PYTHON_LITERAL",
            "参数只能使用有限数字、文本、布尔值、空值、列表或字符串键字典。",
        )


def check_port(spec, name, refs):
    if name not in spec["inputs"]:
        raise GmlError(
            "UNKNOWN_INPUT", f"找不到入口「{name}」，请检查拼图定义。", port=name
        )
    if (name in spec.get("multipleInputs", {})) != isinstance(refs, list):
        raise GmlError(
            "PYTHON_INPUT",
            f"请检查入口「{name}」接收的是单块拼图还是拼图列表。",
            port=name,
        )
