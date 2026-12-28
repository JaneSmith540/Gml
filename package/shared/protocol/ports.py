"""把拼图声明整理为同一份输入输出协议，供执行器和画布读取。"""

from dataclasses import dataclass

from .data import Data
from .model import Model

Port = Data | Model

# 短名仅用于拼图声明。通用入口检查状态和能力，不限制模型角色或模型库。
_INPUTS = {
    "Frame": Data("Table", modalities=("tabular",)),
    "Prepared": Data("Prepared", modalities=("tabular",)),
    "Report": Data("Report"),
    "ConfigurableModel": Model("configure", role="estimator", state="definition"),
    "ModelDefinition": Model(role="estimator", state="definition"),
    "Fitted": Model("predict", state="ready"),
    "Preprocessor": Model("transform", state="ready"),
}
_OUTPUTS = {
    **_INPUTS,
    "Fitted": Model("predict", role="estimator", state="ready"),
    "Preprocessor": Model("transform", role="transformer", state="ready"),
}


def _port(value: str | Port, names) -> Port:
    return names[value] if isinstance(value, str) else value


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
            name: tuple(_port(value, _INPUTS) for value in accepted.get(name, (kind,)))
            for name, kind in spec["inputs"].items()
        }
        if "outputs" in spec:
            outputs = {
                name: _port(value, _OUTPUTS) for name, value in spec["outputs"].items()
            }
            return cls(inputs, outputs, spec.get("defaultOutput"), advisory)
        return cls(
            inputs, {"output": _port(spec["output"], _OUTPUTS)}, "output", advisory
        )

    def accepts(self, name, source: Port, *, allow_unspecified=False):
        return any(
            option.accepts(source, allow_unspecified=allow_unspecified)
            for option in self.inputs.get(name, ())
        )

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
