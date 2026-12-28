"""定位训练表、目标列和 sklearn 模型参数中的问题。"""

from contextlib import contextmanager

from ..ml.tasks import EXECUTION_LABELS, TASKS
from .base import GmlError
from .parameters import check_integer
from .tasks import check_task


# 这几项需要另一个估计器或特殊对象，不能由参数表单提供。
UNSUPPORTED_ARGUMENTS = frozenset(
    {"estimator", "regressor", "transformer", "solver_options"}
)


def check_options(algorithm, seed, max_depth, task, target, kwargs):
    if not isinstance(algorithm, str) or not algorithm:
        raise GmlError(
            "INVALID_ALGORITHM",
            "请从「训练模型」的算法列表中选择一个模型。",
            field="algorithm",
        )
    check_integer("seed", seed, "随机种子", 0, 2**32 - 1)
    check_integer("max_depth", max_depth, "树的最大深度", 1)
    check_task(task)
    if not isinstance(target, str):
        raise GmlError("INVALID_TARGET_COLUMN", "请填写要预测的列名。", field="target")
    if not isinstance(kwargs, dict) or not all(
        isinstance(name, str) for name in kwargs
    ):
        raise GmlError(
            "INVALID_MODEL_OPTIONS", "请将模型参数写成 JSON 对象。", field="kwargs"
        )


def check_algorithm(name, spec, task, target_task, *, provider=None):
    if spec is None or (provider is not None and spec.provider != provider):
        raise GmlError(
            "INVALID_ALGORITHM",
            f"当前模型库不支持「{name}」。请从算法列表中重新选择。",
            field="algorithm",
        )
    if spec.task != task or target_task not in spec.tasks:
        label = (
            EXECUTION_LABELS[task] if spec.task != task else TASKS[target_task].label
        )
        raise GmlError(
            "ALGORITHM_TASK_MISMATCH",
            f"「{name}」不适用于{label}。请选择{label}算法，或检查「预测任务」。",
            field="algorithm",
        )


def check_prepared(prepared, target, exclude):
    if target and target != prepared.target:
        raise GmlError(
            "TARGET_CHANGED",
            "请在「处理特征」中选择相同的目标列，避免把答案当作输入。",
            field="target",
        )
    if exclude:
        raise GmlError(
            "PREPARED_EXCLUDE",
            "请在「处理特征」中选择要忽略的原始列。",
            field="exclude",
        )


def check_labels(prepared):
    if not prepared.target:
        raise GmlError(
            "MISSING_TARGET", "请指定要预测的目标列，例如「销量」。", field="target"
        )
    return prepared.data[prepared.target]


def check_classes(y, task):
    if task != "classification":
        return task
    count = y.n_unique()
    if count < 2:
        raise GmlError(
            "ONLY_ONE_CLASS",
            "训练数据只有一个类别。请调整划分或补充其他类别的样本。",
            port="data",
        )
    return "binary" if count == 2 else "multiclass"


def check_supported_argument(key):
    if key in UNSUPPORTED_ARGUMENTS:
        raise GmlError(
            "UNSUPPORTED_MODEL_ARGUMENT",
            f"「额外模型参数」不支持指定「{key}」。请移除该参数。",
            field=f"kwargs.{key}",
        )


def check_kwargs(model, kwargs):
    supported = model.get_params(deep=False)
    for key in kwargs:
        check_supported_argument(key)
        if key not in supported:
            raise GmlError(
                "UNKNOWN_MODEL_ARGUMENT",
                f"{type(model).__name__} 没有参数「{key}」。请核对参数名。",
                field=f"kwargs.{key}",
            )


@contextmanager
def fitting(algorithm):
    try:
        yield
    except GmlError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise GmlError(
            "FIT_FAILED",
            f"模型 {algorithm} 无法拟合。请检查模型参数、特征值和目标列。",
            field="kwargs",
        ) from exc
