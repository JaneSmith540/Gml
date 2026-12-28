"""按角色、状态、模型库和能力检查连线，无需导入模型库。"""

from dataclasses import dataclass
from inspect import getattr_static, ismethoddescriptor
from types import MemberDescriptorType

from package.shared._error.model_contract import check_capabilities, check_model_fields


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
    role: str | None
    state: str | None
    provider: str | None

    def __init__(self, *capabilities: str, role=None, state=None, provider=None):
        check_capabilities(capabilities)
        check_model_fields(role, state, provider)
        object.__setattr__(self, "capabilities", frozenset(capabilities))
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "provider", provider)

    def to_dict(self) -> dict:
        fields = {"kind": "Model", "capabilities": sorted(self.capabilities)}
        for name in ("role", "state", "provider"):
            if (value := getattr(self, name)) is not None:
                fields[name] = value
        return fields

    def accepts(self, other: "Model", *, allow_unspecified=False) -> bool:
        """入口只限制明确声明的字段。出口可以提供额外能力。"""
        if not isinstance(other, Model) or not self.capabilities <= other.capabilities:
            return False
        for name in ("role", "state", "provider"):
            required, provided = getattr(self, name), getattr(other, name)
            if required is None or (allow_unspecified and provided is None):
                continue
            if provided != required:
                return False
        return True

    @classmethod
    def from_object(cls, obj, *, extra=()) -> "Model":
        """只检查方法。具有 predict 方法的对象也可能尚未训练，不能据此推断状态。"""
        names = (*_METHODS, extra) if isinstance(extra, str) else (*_METHODS, *extra)
        check_capabilities(names)
        return cls(*(name for name in names if _has_method(obj, name)))
