"""声明模型支持的输入组合和任务，不保存已拟合的实例。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    cls: type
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
