"""按输入组合查询模型。画布和训练读取相同的声明。"""

from importlib.util import find_spec

from .._error.tasks import check_modalities, check_unique_model
from .modalities import MODALITIES
from .providers import sklearn, time_series
from .specs import ModelSpec
from .tasks import (
    EXECUTION_LABELS,
    LEARNING_MODES,
    TASKS,
    TASK_PIECES,
    LEGACY_TASKS,
    TRAINING_TASKS,
)

# 保留已有工作流中随任务选择模型的三个名称。
LINEAR_ITERATIONS = sklearn.LINEAR_ITERATIONS
_CLASSIFIERS = {
    "linear": "LogisticRegression",
    "tree": "DecisionTreeClassifier",
    "forest": "RandomForestClassifier",
}
_REGRESSORS = {
    "linear": "LinearRegression",
    "tree": "DecisionTreeRegressor",
    "forest": "RandomForestRegressor",
}
ALIASES = {
    "classification": _CLASSIFIERS,
    "multilabel": _CLASSIFIERS.copy(),
    "quantile": {"linear": "QuantileRegressor"},
    "regression": _REGRESSORS,
    "multioutput": _REGRESSORS.copy(),
}


def _raw_defaults(classifier, regressor):
    return {
        "classification": classifier,
        "binary": classifier,
        "multiclass": classifier,
        "regression": regressor,
    }


# 每一组输入都需要独立的读取方式。面板和运行时共用支持的组合及默认算法。
INPUT_DEFAULTS = {
    ("tabular",): {
        key: "linear" for key in ("auto", *TRAINING_TASKS) if key != "forecasting"
    },
    ("text",): _raw_defaults("TfidfLogisticRegression", "TfidfRidge"),
    ("image",): _raw_defaults("PixelLogisticRegression", "PixelRidge"),
    ("image", "text"): _raw_defaults("PixelTfidfLogisticRegression", "PixelTfidfRidge"),
    ("time_series",): {"forecasting": "NaiveForecaster"},
}

# 只有旧版任务名才隐含文本、图片等输入。时间序列预测默认读取时间序列。
TASK_DEFAULTS = {
    task: {"modalities": inputs, "algorithm": defaults[spec.execution]}
    for inputs, defaults in INPUT_DEFAULTS.items()
    for task, spec in LEGACY_TASKS.items()
    if task == "_".join((*inputs, spec.execution))
}
TASK_DEFAULTS["forecasting"] = {
    "modalities": ("time_series",),
    "algorithm": INPUT_DEFAULTS[("time_series",)]["forecasting"],
}


def resolve_training_input(task, modalities):
    required = TASK_DEFAULTS.get(task, {}).get("modalities")
    if task in LEGACY_TASKS:
        task = LEGACY_TASKS[task].execution
    if modalities is None:
        modalities = required or ("tabular",)
    supported = [
        inputs for inputs, defaults in INPUT_DEFAULTS.items() if task in defaults
    ]
    inputs = check_modalities(modalities, supported, required)
    return task, inputs, INPUT_DEFAULTS[inputs][task]


# 仅登记受信任的发现函数，加载本模块时不会导入第三方模型库。
PROVIDERS = {
    "sklearn": ("scikit-learn", sklearn.training_estimators),
    "gml": ("GML", time_series.estimators),
}


def models_for(
    modalities: tuple[str, ...], *, task: str | None = None
) -> dict[str, ModelSpec]:
    """输入必须满足完整组合。task 可用工作流任务名或更具体的搜索任务名。"""
    if task in LEGACY_TASKS:
        if set(modalities) != set(TASK_DEFAULTS[task]["modalities"]):
            return {}
        task = LEGACY_TASKS[task].execution
    return _matching({frozenset(modalities)}, task)


_SKLEARN_INPUTS = {frozenset(key) for key in INPUT_DEFAULTS if key != ("time_series",)}


def training_models(*, include_tabular=True):
    """定义模型和搜索可跨模态浏览，实际拟合仍要求模态完全一致。"""
    inputs = {frozenset({"time_series"})}
    if include_tabular:
        inputs.update(_SKLEARN_INPUTS)
    return _matching(inputs, None)


def _matching(inputs, task):
    models = {}
    for provider, (_, discover) in PROVIDERS.items():
        if discover is sklearn.training_estimators and (
            _SKLEARN_INPUTS.isdisjoint(inputs) or not find_spec("sklearn")
        ):
            continue
        for name, model in discover().items():
            if frozenset(model.modalities) not in inputs:
                continue
            if task and task != model.task and task not in model.tasks:
                continue
            check_unique_model(name, provider, models)
            models[name] = model
    return models


def search_catalog():
    """只导出筛选所需的名称。可用的任务和模态由各模型的声明决定。"""
    return {
        "inputs": [
            {"modalities": list(inputs), "defaults": defaults.copy()}
            for inputs, defaults in INPUT_DEFAULTS.items()
        ],
        "taskDefaults": {
            task: {**spec, "modalities": list(spec["modalities"])}
            for task, spec in TASK_DEFAULTS.items()
        },
        "taskPieces": TASK_PIECES.copy(),
        "modalities": MODALITIES.copy(),
        "learningModes": LEARNING_MODES.copy(),
        "providers": {key: label for key, (label, _) in PROVIDERS.items()},
        "tasks": {
            **EXECUTION_LABELS,
            **{key: task.label for key, task in (TASKS | LEGACY_TASKS).items()},
        },
        "execution": {
            key: task.execution for key, task in (TASKS | LEGACY_TASKS).items()
        },
    }
