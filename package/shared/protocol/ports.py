"""把拼图声明整理为同一份输入输出协议，供执行器和画布读取。"""

from dataclasses import dataclass

from .data import Data
from .model import Model

Port = Data | Model

# 拼图可以用下列短名声明端口，也可以直接使用 Data 或 Model。
_TYPES = {
    "Frame": Data("Table"),
    "Prepared": Data("Prepared"),
    "Report": Data("Report"),
    "ModelDefinition": Data("ModelDefinition"),
    "ConfiguredModel": Data("ConfiguredModel"),
    "Fitted": Model("predict"),
    "Preprocessor": Model("transform"),
}


def _port(value: str | Port) -> Port:
    return _TYPES[value] if isinstance(value, str) else value


@dataclass(frozen=True)
class Ports:
    inputs: dict[str, tuple[Port, ...]]
    outputs: dict[str, Port]
    default: str | None
    advisory: bool = False

    @classmethod
    def from_spec(cls, spec):
        advisory = spec.get("advisory", False)
        accepted = spec.get("accepts", {})
        inputs = {
            name: tuple(_port(value) for value in accepted.get(name, (kind,)))
            for name, kind in spec["inputs"].items()
        }
        if "outputs" in spec:
            outputs = {name: _port(value) for name, value in spec["outputs"].items()}
            return cls(inputs, outputs, spec.get("defaultOutput"), advisory)
        return cls(inputs, {"output": _port(spec["output"])}, "output", advisory)

    def accepts(self, name, source: Port):
        return any(option.accepts(source) for option in self.inputs.get(name, ()))

    def to_dict(self):
        result = {
            "inputs": {
                key: [p.to_dict() for p in choices]
                for key, choices in self.inputs.items()
            },
            "outputs": {key: p.to_dict() for key, p in self.outputs.items()},
        }
        if self.advisory:
            result["advisory"] = True
        if self.default:
            result["defaultOutput"] = self.default
        return result
