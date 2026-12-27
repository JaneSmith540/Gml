"""声明模型支持的输入组合和任务，不保存已拟合的实例。"""

from dataclasses import dataclass
from typing import Protocol


class ModelExecution(Protocol):
    """模型库负责构造和拟合。传入处理后的特征表和目标列，由模型库转换格式。"""

    def fields(self, spec: "ModelSpec") -> dict: ...

    def create(
        self, spec: "ModelSpec", *, algorithm, seed, max_depth, kwargs
    ) -> object: ...

    def fit(self, model, x, y) -> object: ...

    def refit(self, model, x, y) -> object:
        """保留配置，返回独立拟合的新模型，不修改传入的实例。"""
        ...


@dataclass(frozen=True)
class ModelSpec:
    cls: type
    execution: ModelExecution
    task: str  # table.Fit@1 运行时使用的任务名
    parameters: frozenset[str]
    label: str
    aliases: tuple[str, ...]
    group: str
    provider: str
    learning_mode: str
    modalities: tuple[str, ...]  # 同时需要的输入，例如图像和文本
    tasks: tuple[str, ...]  # 可分别完成的任务，例如二分类或多分类


@dataclass(frozen=True)
class TaskSpec:
    label: str
    # 已接入的任务指向现有执行方式。空值只供浏览，不能用于训练。
    execution: str | None = None
