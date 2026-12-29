"""声明模型支持的输入组合和任务，不保存已拟合的实例。"""

from dataclasses import dataclass
from typing import Protocol


class ModelExecution(Protocol):
    """模型库负责构造和拟合。表格使用特征和目标列，时间序列使用原始历史和预测配置。"""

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
    task: str  # 注册时为默认执行方式，创建模型时为本次选定的执行方式
    parameters: frozenset[str]
    label: str
    aliases: tuple[str, ...]
    group: str
    provider: str
    learning_mode: str
    modalities: tuple[str, ...]  # 同时需要的输入，例如图像和文本
    tasks: tuple[str, ...]  # 可分别完成的任务，例如二分类或多分类
    requirement: str = ""  # 模型对处理后的特征或目标列的额外要求


@dataclass(frozen=True)
class TaskSpec:
    label: str
    # 训练使用的执行方式。同名任务在其他场景下需要另行接入。
    execution: str | None = None


@dataclass(frozen=True)
class TaskDetails:
    """同一任务在不同场景下可以有不同的输入、参数和输出。"""

    example: str
    inputs: str
    parameters: str
    outputs: str


@dataclass(frozen=True)
class SceneSpec:
    label: str
    tasks: dict[str, TaskDetails]
