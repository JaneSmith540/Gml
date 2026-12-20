"""用方法名声明模型能力，检查端口时无需导入模型库。"""

from dataclasses import dataclass
from inspect import getattr_static, ismethoddescriptor
from types import MemberDescriptorType

from package.shared._error.model_contract import check_capabilities


_METHODS = ("fit", "transform", "predict", "predict_proba", "inverse_transform")


def _has_method(obj, name):
    # 不枚举属性，也不读取 property 或缓存属性，避免触发模型计算。
    member = getattr_static(obj, name, None)
    if isinstance(member, (staticmethod, classmethod)):
        return callable(member.__func__)
    if callable(member):
        return True
    # sklearn 用包装后的描述符按实例决定方法是否可用，例如 Pipeline 的 predict。
    if isinstance(member, MemberDescriptorType) or (
        ismethoddescriptor(member)
        and callable(getattr_static(member, "__wrapped__", None))
    ):
        return callable(getattr(obj, name, None))
    return False


@dataclass(frozen=True, slots=True, init=False)
class Model:
    """一组可用或必需的方法。一个模型可以同时转换特征和预测。"""

    capabilities: frozenset[str]

    def __init__(self, *capabilities: str):
        check_capabilities(capabilities)
        object.__setattr__(self, "capabilities", frozenset(capabilities))

    def to_dict(self) -> dict:
        return {"kind": "Model", "capabilities": sorted(self.capabilities)}

    def accepts(self, other: "Model") -> bool:
        """输入端声明必需的能力，输出端可以提供更多能力。"""
        return isinstance(other, Model) and self.capabilities <= other.capabilities

    @classmethod
    def from_object(cls, obj, *, extra=()) -> "Model":
        """只检查常见方法和调用方明确指定的扩展方法，不执行它们。"""
        names = (*_METHODS, extra) if isinstance(extra, str) else (*_METHODS, *extra)
        check_capabilities(names)
        return cls(*(name for name in names if _has_method(obj, name)))
