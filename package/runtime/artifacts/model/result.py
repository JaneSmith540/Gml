"""从画布结果中取出可独立使用的模型或特征处理规则。"""

from pathlib import Path
from typing import Literal

from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.training import Fitted, TrainingResult

from .save import save_model


def model_kind(value) -> Literal["model", "preprocessor"] | None:
    if isinstance(value, (TrainingResult, Fitted)):
        return "model"
    if isinstance(value, (Prepared, Preprocessor)):
        return "preprocessor"
    return None


def save_model_result(value, *, directory) -> Path:
    """只提取已拟合的状态，训练表和缓存预测保留在内核中。"""
    if isinstance(value, TrainingResult):
        value = value.fitted
    elif isinstance(value, Prepared):
        value = value.rules
    return save_model(value, directory=directory)
