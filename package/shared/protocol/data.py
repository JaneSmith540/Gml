"""描述数据结构，不包装或复制实际数据。"""

from dataclasses import dataclass
from numbers import Number
import sys

from package.shared._error.data_contract import (
    check_format,
    check_modalities,
    unknown_data,
)


@dataclass(frozen=True, init=False)
class Data:
    """格式决定如何处理数据。训练集、验证集和预测表可以共用 Table。"""

    format: str
    modalities: frozenset[str]

    def __init__(self, format: str, *, modalities=()):
        check_format(format)
        check_modalities(modalities)
        object.__setattr__(self, "format", format)
        object.__setattr__(self, "modalities", frozenset(modalities))

    def accepts(self, other, *, allow_unspecified=False) -> bool:
        # 与模型注册表一致。要求图文时，只有图像，或额外携带音频，都属于不同组合。
        return (
            isinstance(other, Data)
            and self.format == other.format
            and (
                not self.modalities
                or self.modalities == other.modalities
                or (allow_unspecified and not other.modalities)
            )
        )

    def to_dict(self) -> dict:
        fields = {"kind": "Data", "format": self.format}
        if self.modalities:
            fields["modalities"] = sorted(self.modalities)
        return fields

    @classmethod
    def from_object(cls, value, *, formats=None) -> "Data":
        """扩展可按 Python 类型声明自己的格式，映射只对这次调用生效。"""
        for native, name in (formats or {}).items():
            if isinstance(value, native):
                return cls(name)

        # 对象所属的库已随对象加载。读取声明无需预装或导入可选计算库。
        polars = sys.modules.get("polars")
        if polars is not None and isinstance(value, polars.DataFrame):
            return cls("Table")
        if isinstance(value, (Number, str, bytes)):
            return cls("Scalar")
        numpy = sys.modules.get("numpy")
        if numpy is not None:
            if isinstance(value, numpy.generic):
                return cls("Scalar")
            if isinstance(value, numpy.ndarray) and value.ndim in (0, 2):
                return cls("Matrix" if value.ndim == 2 else "Scalar")
        sparse = sys.modules.get("scipy.sparse")
        if sparse is not None and sparse.issparse(value) and value.ndim == 2:
            return cls("SparseMatrix")
        unknown_data(value)
