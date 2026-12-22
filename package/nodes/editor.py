"""运行 python -m package.nodes.editor 输出画布可用的拼图目录。"""

from copy import deepcopy
import json

from package.shared.protocol.ports import Ports

from .catalog import specifications
from .custom import use_pieces


def _labels(spec, ports, direction, fallback):
    """按端口名取标签。单个标签只适用于一个端口，避免多个出口同名。"""
    labels = spec.get(f"{direction}Labels", {})
    if len(ports) == 1:
        fallback = spec.get(f"{direction}Label") or fallback
    return {
        name: labels.get(name) or (fallback if len(ports) == 1 else f"{fallback} {i}")
        for i, name in enumerate(ports, 1)
    }


def editor_catalog(entries=None) -> dict:
    """只导出画布所需的声明，编辑参数时不改变拼图的默认值。"""
    catalog = {}
    for key, spec in specifications() if entries is None else entries:
        ports = Ports.from_spec(spec)
        catalog[key] = {
            "label": spec["label"],
            "description": spec["description"],
            "category": spec["category"],
            "contract": ports.to_dict(),
            "inputLabels": _labels(spec, ports.inputs, "input", "输入"),
            "outputLabels": _labels(spec, ports.outputs, "output", "输出"),
            "optionalInputs": list(spec.get("optionalInputs", ())),
            "multipleInputs": dict(spec.get("multipleInputs", {})),
            "params": deepcopy(spec.get("params", {})),
        }
    return catalog


if __name__ == "__main__":
    # 静态资源只编入内置声明。每个项目的自定义拼图随本机服务加载。
    with use_pieces({}):
        print(json.dumps(editor_catalog(), ensure_ascii=True, allow_nan=False))
