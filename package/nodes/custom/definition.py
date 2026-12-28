"""只读 Python 字面量声明。拼图库不导入用户模块。"""

import ast
import keyword
import math
import re
import sys

from package.shared._error.custom import require
from package.shared._error.parameters import check_integer, check_parameters
from package.shared.protocol.data import Data
from package.shared.protocol.model import Model


def _name(value):
    require(
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", value)
        and not keyword.iskeyword(value)
        and value not in {"prototype", "constructor"},
        f"「{value}」不能用作标识符。请使用字母开头的英文名、数字或下划线，最多 48 个字符。",
    )
    return value


def _label(field):
    label = field.get("label") if isinstance(field, dict) else None
    require(
        isinstance(label, str) and label.strip(), "请填写拼图、端口和参数的显示名称。"
    )
    return label


def _port_type(key, value):
    # 保留旧的字符串写法。字典沿用内置端口导出的格式，只读取声明。
    if isinstance(value, str):
        if value.startswith("Model:"):
            return Model(*value[6:].split(","))
        return Data(value)
    require(isinstance(value, dict), f"请填写「{key}」的端口类型。")
    kind = value.get("kind")
    if kind == "Data":
        require(
            value.keys() <= {"kind", "format", "modalities"},
            f"请检查「{key}」的数据格式和模态字段。",
        )
        return Data(value.get("format"), modalities=value.get("modalities", ()))
    require(kind == "Model", f"「{key}」的 kind 需要填写 Data 或 Model。")
    capabilities = value.get("capabilities", [])
    require(
        value.keys() <= {"kind", "capabilities", "role", "state", "provider"}
        and isinstance(capabilities, list),
        f"请检查「{key}」的模型字段，capabilities 需要用列表填写。",
    )
    return Model(
        *capabilities,
        role=value.get("role"),
        state=value.get("state"),
        provider=value.get("provider"),
    )


def _ports(fields):
    require(isinstance(fields, dict), "请用字典声明输入和输出。")
    labels, ports = {}, {}
    for key, field in fields.items():
        labels[_name(key)] = _label(field)
        ports[key] = _port_type(key, field.get("type"))
    return ports, labels


def _parameters(fields, inputs):
    require(isinstance(fields, dict), "请用字典声明 params。")
    params = {}
    for name, field in fields.items():
        require(_name(name) not in inputs, f"参数「{name}」与输入重名。")
        label = _label(field)
        kind = field.get("kind")
        require(
            kind in ("int", "float", "text") and "default" in field,
            f"请为「{name}」选择 int、float 或 text 并填写默认值。",
        )
        params[name] = {"kind": kind, "label": label, "default": field["default"]}
        if kind == "int":
            low = field.get("min", -(2**53 - 1))
            check_integer(name, low, label, -(2**53 - 1), 2**53 - 1)
            params[name]["min"] = low
        elif kind == "float" and "min" in field:
            require(_numeric(field["min"]), f"「{name}」的下限必须是数字。")
            params[name]["min"] = field["min"]
    check_values({name: field["default"] for name, field in params.items()}, params)
    return params


def _numeric(value):
    return (
        type(value) in (float, int)
        and abs(value) <= sys.float_info.max
        and math.isfinite(value)
    )


def check_values(values, fields):
    check_parameters(values, fields)
    for key, value in values.items():
        field = fields[key]
        if field["kind"] == "text":
            require(isinstance(value, str), f"请在「{field['label']}」中填写文本。")
        elif field["kind"] == "float":
            require(
                _numeric(value) and value >= field.get("min", -math.inf),
                f"请检查「{field['label']}」的数值和下限。",
            )


def definition(source):
    body = ast.parse(source).body
    declarations = [
        item.value
        for item in body
        if isinstance(item, ast.Assign)
        and len(item.targets) == 1
        and isinstance(item.targets[0], ast.Name)
        and item.targets[0].id == "PIECE"
    ]
    require(len(declarations) == 1, "请用 PIECE = {...} 声明一块拼图。")
    require(
        any(
            isinstance(item, ast.FunctionDef) and item.name == "execute"
            for item in body
        ),
        "请定义 execute 函数。",
    )
    info = ast.literal_eval(declarations[0])
    require(isinstance(info, dict), "PIECE 必须是字典。")
    key = _name(info.get("id"))
    version = info.get("version")
    check_integer("version", version, "版本号", 1, 2**53 - 1)
    inputs, input_labels = _ports(info.get("inputs", {}))
    outputs, output_labels = _ports(info.get("outputs"))
    require(outputs, "请至少声明一个输出。")
    require("output" not in outputs or len(outputs) == 1, "output 只用于单个输出。")
    description = info.get("description", "")
    require(isinstance(description, str), "请用文本填写拼图说明。")
    requirements = info.get("requirements", [])
    require(
        isinstance(requirements, list)
        and all(
            isinstance(dep, str)
            and re.fullmatch(
                r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?(?:==[a-zA-Z0-9][a-zA-Z0-9._+-]*)?",
                dep,
            )
            for dep in requirements
        ),
        "依赖请填写包名或精确版本，例如 numpy==2.2.0。",
    )
    spec = {
        "label": f"{_label(info)} · v{version}",
        "description": description,
        "category": "我的拼图",
        "inputs": inputs,
        "inputLabels": input_labels,
        "outputLabels": output_labels,
        "params": _parameters(info.get("params", {}), inputs),
        "advisory": True,
        "cache": False,
    }
    if list(outputs) == ["output"]:
        spec["output"] = outputs["output"]
    else:
        spec["outputs"] = outputs
    return f"custom.{key}@{version}", spec, tuple(requirements)
