"""校验模型定义和训练前可确定的参数，不创建估计器。"""

from contextlib import contextmanager

from ..ml.registry import ALIASES, models_for
from ..model_options import ConfiguredModel, ModelDefinition
from .base import GmlError
from .train import check_options, check_supported_argument


def check_definition(value, *, allow_configured=True):
    if isinstance(value, ModelDefinition):
        return
    if allow_configured and isinstance(value, ConfiguredModel):
        return
    source = "「选择模型」或「配置模型」" if allow_configured else "「选择模型」"
    raise GmlError(
        "INVALID_MODEL_DEFINITION",
        f"请将{source}的输出接到「模型定义」。",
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
        if algorithm in models_for(("tabular",)):
            return [algorithm]
    raise GmlError(
        "INVALID_ALGORITHM", "请从算法列表中选择可用的模型。", field="algorithm"
    )


def check_configuration(algorithm, max_depth, seed, kwargs):
    check_options(algorithm, seed, max_depth, "auto", "", kwargs)
    names = check_algorithm(algorithm)
    if not kwargs:
        return

    # 任务未定时，至少有一种候选模型能同时接收这些参数。
    models = models_for(("tabular",))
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
