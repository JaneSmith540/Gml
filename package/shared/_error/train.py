"""定位训练表、目标列和 sklearn 模型参数中的问题。"""

from contextlib import contextmanager

import polars as pl

from ..ml.tasks import (
    EXECUTION_LABELS,
    MULTI_TARGET_TASKS,
    TASKS,
    TRAINING_TASKS,
    LEGACY_TASKS,
    task_label,
)
from .base import GmlError
from .parameters import check_integer
from .prepare import (
    check_indicators,
    check_labels as check_label_columns,
    check_numeric_targets,
)


# 只开放已明确输入条件的模型。算法目录和运行错误共用同一份说明。
FEATURE_REQUIREMENTS = dict.fromkeys(
    ("MultinomialNB", "ComplementNB"),
    "处理后的特征必须非负。Z-score 可能产生负数。若原值非负，请在「处理特征」中将「标准化方法」设为「无」。",
)
FEATURE_REQUIREMENTS["CategoricalNB"] = (
    "处理后的特征必须是非负整数。请在「处理特征」中将「标准化方法」设为「无」。"
)
_RADIUS = {"RadiusNeighborsRegressor", "RadiusNeighborsClassifier"}
_RADIUS_HINT = "每个预测样本的半径范围内都要有训练样本。请调大半径 radius。"
_CANONICAL = {"CCA", "PLSCanonical"}
_CANONICAL_HINT = "成分数 n_components 不能超过训练行数、特征数和目标列数。"
DIMENSION_REQUIREMENTS = {
    **dict.fromkeys(_RADIUS, _RADIUS_HINT),
    **dict.fromkeys(_CANONICAL, _CANONICAL_HINT),
    "IsotonicRegression": "处理后只能有一列特征。",
    "OrthogonalMatchingPursuit": "用于多目标回归时，处理后至少需要两列特征。",
    "PLSRegression": "成分数 n_components 不能超过训练行数和处理后的特征数。",
}
SEMI_SUPERVISED = {"LabelPropagation", "LabelSpreading", "SelfTrainingClassifier"}
TARGET_REQUIREMENTS = {
    **dict.fromkeys(
        SEMI_SUPERVISED, "用数字 -1 表示未标注行。已标注的行至少要有两个类别。"
    ),
    "ClassifierChain": "每折训练时，每个标签列都要同时包含 0 和 1。",
    "MultiOutputClassifier": "使用逻辑回归时，每折训练的每个标签列都要同时包含 0 和 1。",
    "FixedThresholdClassifier": "只支持二分类。可以用 threshold 指定判定阈值。",
    "TunedThresholdClassifierCV": "只支持二分类。每个类别应有足够的样本进行内部交叉验证。",
    "GammaRegressor": "目标列中的值必须都大于 0。",
    "PoissonRegressor": "目标列中的值必须非负，且至少有一个正数。",
}

# 这几项需要另一个估计器或特殊对象，不能由参数表单提供。
UNSUPPORTED_ARGUMENTS = frozenset(
    {
        "estimator",
        "estimators",
        "base_estimator",
        "final_estimator",
        "regressor",
        "transformer",
        "solver_options",
    }
)


def _check_training_task(task):
    if task in ("auto", *EXECUTION_LABELS, *TRAINING_TASKS, *LEGACY_TASKS):
        return
    if isinstance(task, str) and task in TASKS:
        message = f"「训练模型」暂不支持{TASKS[task].label}。请重新选择「预测任务」。"
    else:
        message = "无法识别「预测任务」。请从已开放的任务中重新选择。"
    raise GmlError("INVALID_TASK", message, field="task")


def check_options(algorithm, seed, max_depth, task, target, kwargs):
    if not isinstance(algorithm, str) or not algorithm:
        raise GmlError(
            "INVALID_ALGORITHM",
            "请从算法列表中选择一个模型。",
            field="algorithm",
        )
    check_integer("seed", seed, "随机种子", 0, 2**32 - 1)
    check_integer("max_depth", max_depth, "树的最大深度", 1)
    _check_training_task(task)
    if not isinstance(target, (str, list)):
        raise GmlError("INVALID_TARGET_COLUMN", "请填写要预测的列名。", field="target")
    if not isinstance(kwargs, dict) or not all(
        isinstance(name, str) for name in kwargs
    ):
        raise GmlError(
            "INVALID_MODEL_OPTIONS", "请将模型参数写成 JSON 对象。", field="kwargs"
        )


def resolve_algorithm(algorithm, task, aliases):
    """快捷名称只在当前任务提供对应模型时有效。"""
    if algorithm in aliases.get(task, {}):
        return aliases[task][algorithm]
    if any(algorithm in group for group in aliases.values()):
        raise GmlError(
            "ALGORITHM_TASK_MISMATCH",
            f"「{algorithm}」不适用于{task_label(task)}，请更换算法或预测任务。",
            field="algorithm",
        )
    return algorithm


def check_algorithm(name, spec, task, target_task, *, provider=None):
    if spec is None or (provider is not None and spec.provider != provider):
        raise GmlError(
            "INVALID_ALGORITHM",
            f"当前模型库不支持「{name}」。请从算法列表中重新选择。",
            field="algorithm",
        )
    if target_task not in spec.tasks:
        label = task_label(task if spec.task != task else target_task)
        advice = f"请选择{label}算法，或检查「预测任务」。"
        if task == "classification" and "quantile" in spec.tasks:
            advice = "请选择分类算法。如果自动判断有误，请将「预测任务」设为「回归」或「分位数回归」。"
        raise GmlError(
            "ALGORITHM_TASK_MISMATCH",
            f"「{name}」不适用于{label}。{advice}",
            field="algorithm",
        )


def check_prepared(prepared, target, exclude, other=None):
    if other is not None and prepared.other is not None:
        raise GmlError(
            "DUPLICATE_VALIDATION",
            "上游已接入验证数据。请只保留一份验证数据。",
            port="other",
        )
    if target != "" and target != prepared.target:
        raise GmlError(
            "TARGET_CHANGED",
            "请在上游的「处理特征」或「提取特征」中选择相同的目标列，避免把答案当作输入。",
            field="target",
        )
    if exclude:
        raise GmlError(
            "PREPARED_EXCLUDE",
            "请在「处理特征」中忽略列，或在「提取特征」中只选需要的输入列。",
            field="exclude",
        )


def check_labels(prepared, task):
    if task in MULTI_TARGET_TASKS:
        check_label_columns(prepared.target)
        if task == "multioutput":
            check_numeric_targets(prepared.data, prepared.target)
            return prepared.data[prepared.target].cast(pl.Float64)
        check_indicators(prepared.data, prepared.target)
        # 布尔列和数值列可以混选，拟合时统一成二值矩阵。
        return prepared.data[prepared.target].cast(pl.UInt8)
    if isinstance(prepared.target, list):
        raise GmlError(
            "MULTIPLE_TARGETS",
            "已选择多个目标列。请选择「多标签分类」或「多目标回归」，或只保留一列。",
            field="task",
        )
    if not prepared.target:
        raise GmlError(
            "MISSING_TARGET", "请指定要预测的目标列，例如「销量」。", field="target"
        )
    return prepared.data[prepared.target]


def labeled_rows(name, y):
    """半监督分类保留未标注行供模型拟合，只在统计类别和验证时排除这些行。"""
    if name in SEMI_SUPERVISED and y.dtype.is_numeric():
        return y != -1
    return None


def check_classes(y, task, requested_task=None, *, name=None):
    if task != "classification":
        return task
    labeled = labeled_rows(name, y)
    if labeled is not None:
        y = y.filter(labeled)
        if y.n_unique() < 2:
            raise GmlError("ONLY_ONE_CLASS", TARGET_REQUIREMENTS[name], field="target")
    count = y.n_unique()
    if (requested_task == "binary" and count != 2) or (
        requested_task == "multiclass" and count < 3
    ):
        expected = "恰好有 2 个" if requested_task == "binary" else "至少有 3 个"
        raise GmlError(
            "TASK_CLASS_MISMATCH",
            f"{TASKS[requested_task].label}要求训练目标{expected}类别，当前有 {count} 个。"
            "请检查「预测任务」和目标列。",
            field="task",
        )
    if count < 2:
        raise GmlError(
            "ONLY_ONE_CLASS",
            "训练数据只有一个类别。请调整划分或补充其他类别的样本。",
            port="data",
        )
    return "binary" if count == 2 else "multiclass"


def check_features(provider, model, x):
    # 同一模型可以用不同的名称登记，输入限制取决于模型本身。
    name = type(model).__name__
    if provider != "sklearn":
        return
    if name in FEATURE_REQUIREMENTS and x.min() < 0:
        raise GmlError(
            "NEGATIVE_FEATURES",
            f"「{name}」{FEATURE_REQUIREMENTS[name]}",
            port="data",
        )
    if name == "CategoricalNB":
        # NaN 交给模型的缺失值校验，避免把空值提示成小数。
        import numpy as np

        if ((x % 1 != 0) & ~np.isnan(x)).any():
            raise GmlError(
                "NON_INTEGER_FEATURES", FEATURE_REQUIREMENTS[name], port="data"
            )
        if hasattr(model, "n_categories_") and (x >= model.n_categories_).any():
            raise GmlError(
                "UNKNOWN_CATEGORY",
                "类别编号超出训练范围。请核对编码或在训练时设置 min_categories。",
                port="data",
            )
    if name in _RADIUS and hasattr(model, "n_samples_fit_"):
        # 分类器可自行指定离群类别。回归器在空邻域会静默输出 NaN。
        if getattr(model, "outlier_label", None) is None:
            neighbors = model.radius_neighbors(x, return_distance=False)
            if any(len(row) == 0 for row in neighbors):
                raise GmlError(
                    "EMPTY_NEIGHBORHOOD", _RADIUS_HINT, field="kwargs.radius"
                )


def check_dimensions(model, x, y):
    """根据每一折编码后的实际宽度检查特征。"""
    name = type(model).__name__
    if (
        name == "OrthogonalMatchingPursuit"
        and isinstance(y, pl.DataFrame)
        and x.width < 2
    ):
        raise GmlError(
            "INSUFFICIENT_FEATURES",
            f"「{name}」{DIMENSION_REQUIREMENTS[name]}请保留更多特征或更换算法。",
            port="data",
        )
    if name == "IsotonicRegression" and x.width != 1:
        raise GmlError(
            "FEATURE_COUNT_MISMATCH", DIMENSION_REQUIREMENTS[name], port="data"
        )
    if name in {*_CANONICAL, "PLSRegression"} and isinstance(model.n_components, int):
        limit = min(x.height, x.width)
        if name in _CANONICAL:
            limit = min(limit, y.width if isinstance(y, pl.DataFrame) else 1)
        if model.n_components > limit:
            raise GmlError(
                "TOO_MANY_COMPONENTS",
                f"「{name}」{DIMENSION_REQUIREMENTS[name]}请将成分数调到 {limit} 或更小。",
                field="kwargs.n_components",
            )


def check_target_range(model, y):
    name = type(model).__name__
    if name == "ClassifierChain" or (
        name == "MultiOutputClassifier"
        and type(model.estimator).__name__ == "LogisticRegression"
    ):
        for column in y:
            if column.n_unique() < 2:
                raise GmlError(
                    "ONLY_ONE_CLASS",
                    f"标签「{column.name}」只有一种取值。{TARGET_REQUIREMENTS[name]}请调整划分或更换算法。",
                    port="data",
                )
    if name == "GammaRegressor" and y.min() <= 0:
        code = "NON_POSITIVE_TARGET"
    elif name == "PoissonRegressor" and (y.min() < 0 or y.max() <= 0):
        code = "INVALID_POISSON_TARGET"
    else:
        return
    raise GmlError(code, f"「{name}」{TARGET_REQUIREMENTS[name]}", field="target")


def check_supported_argument(key):
    if key in UNSUPPORTED_ARGUMENTS:
        raise GmlError(
            "UNSUPPORTED_MODEL_ARGUMENT",
            f"「额外模型参数」不支持指定「{key}」。请移除该参数。",
            field=f"kwargs.{key}",
        )


def check_single_quantile(value):
    if isinstance(value, (list, tuple)):
        raise GmlError(
            "INVALID_QUANTILE",
            "普通回归只接受一个分位数，如 0.5。要填写一组分位数，请将「预测任务」设为「分位数回归」。",
            field="kwargs.quantile",
        )


def check_base_options(spec, kwargs):
    if spec.provider != "sklearn":
        return
    for key in ("base_model", "second_model"):
        if key not in kwargs:
            continue
        choices = spec.execution.fields(spec)[key]["choices"]
        if not isinstance(kwargs[key], str) or kwargs[key] not in choices:
            raise GmlError(
                "INVALID_BASE_MODEL",
                f"「{spec.label}」的基础模型只能选择{'、'.join(choices)}。",
                field=f"kwargs.{key}",
            )


def check_kwargs(spec, kwargs):
    for key in kwargs:
        check_supported_argument(key)
        if key not in spec.parameters:
            raise GmlError(
                "UNKNOWN_MODEL_ARGUMENT",
                f"「{spec.label}」不支持参数「{key}」。请核对参数名。",
                field=f"kwargs.{key}",
            )
    check_base_options(spec, kwargs)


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
