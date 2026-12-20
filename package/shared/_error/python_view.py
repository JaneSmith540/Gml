"""将工作流与 Python 互转时的问题定位到参数或拼图端口。"""

import math

from .base import GmlError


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
