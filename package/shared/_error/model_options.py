"""校验模型定义和训练前可确定的参数，不创建估计器。"""

from contextlib import contextmanager

from ..ml.registry import ALIASES, training_models
from ..ml.tasks import normalize_quantiles
from ..model_options import ModelDefinition
from .base import GmlError
from .forecasting import check_forecast_options
from .train import check_base_options, check_options, check_supported_argument


def check_definition(value):
    if not isinstance(value, ModelDefinition):
        raise GmlError(
            "INVALID_MODEL_DEFINITION",
            "请将「定义模型」的输出接到「模型定义」。",
            port="definition",
        )


@contextmanager
def using_definition(definition):
    """任务在训练时才确定。此时发现不兼容，定位到可见的模型入口。"""
    try:
        yield
    except GmlError as exc:
        if definition is None or (exc.field or "").split(".")[0] not in (
            "algorithm",
            "kwargs",
        ):
            raise
        raise GmlError(
            exc.code,
            f"{exc.message}请检查「模型定义」连接的上游拼图。",
            port="definition",
            details=exc.details,
        ) from exc


def check_algorithm(algorithm):
    """常用算法在训练时才根据目标列选择具体模型。"""
    if isinstance(algorithm, str) and algorithm:
        names = [group[algorithm] for group in ALIASES.values() if algorithm in group]
        if names:
            return names
        if algorithm in training_models():
            return [algorithm]
    raise GmlError(
        "INVALID_ALGORITHM", "请从算法列表中选择可用的模型。", field="algorithm"
    )


def check_model_options(algorithm, max_depth, seed, kwargs):
    check_options(algorithm, seed, max_depth, "auto", "", kwargs)
    names = check_algorithm(algorithm)
    if not kwargs:
        return

    # 任务未定时，至少有一种候选模型能同时接收这些参数。
    models = training_models()
    candidates = [models[name] for name in names if name in models]
    for key in kwargs:
        check_supported_argument(key)
        candidates = [spec for spec in candidates if key in spec.parameters]
        if not candidates:
            raise GmlError(
                "UNKNOWN_MODEL_ARGUMENT",
                f"所选算法不支持参数「{key}」或这组参数的组合，请核对参数名。",
                field=f"kwargs.{key}",
            )
    if len(candidates) == 1:
        check_base_options(candidates[0], kwargs)
    if any(spec.task == "forecasting" for spec in candidates):
        check_forecast_options(algorithm, kwargs)
    if "quantile" in kwargs and any("quantile" in spec.tasks for spec in candidates):
        normalize_quantiles(kwargs["quantile"])
