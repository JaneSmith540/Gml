"""选择和配置模型只产生训练所需的说明，不持有样本或已拟合的实例。"""

from copy import deepcopy
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelDefinition:
    """保留用户选择的名称。常用算法要等训练任务确定后才能解析。"""

    algorithm: str

    def configure(self, *, max_depth=6, seed=42, kwargs=None):
        from ._error.model_options import check_configuration

        options = {} if kwargs is None else kwargs
        check_configuration(self.algorithm, max_depth, seed, options)
        return ConfiguredModel(self.algorithm, max_depth, seed, options)


@dataclass(frozen=True, init=False)
class ConfiguredModel:
    """多个训练分支可以复用同一份配置，嵌套参数也不能互相修改。"""

    algorithm: str
    max_depth: int
    seed: int
    _kwargs: dict = field(repr=False)

    def __init__(self, algorithm, max_depth=6, seed=42, kwargs=None):
        object.__setattr__(self, "algorithm", algorithm)
        object.__setattr__(self, "max_depth", max_depth)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(
            self, "_kwargs", deepcopy(kwargs) if kwargs is not None else {}
        )

    @property
    def kwargs(self):
        return deepcopy(self._kwargs)

    def to_params(self):
        return {
            "algorithm": self.algorithm,
            "max_depth": self.max_depth,
            "seed": self.seed,
            "kwargs": self.kwargs,
        }
