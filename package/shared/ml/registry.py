"""按输入组合查询模型。画布和训练读取相同的声明。"""

from .._error.tasks import check_unique_model
from .modalities import MODALITIES
from .providers import sklearn
from .specs import ModelSpec
from .tasks import EXECUTION_LABELS, LEARNING_MODES, TASKS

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

# 仅登记受信任的发现函数，加载本模块时不会导入第三方模型库。
PROVIDERS = {"sklearn": ("scikit-learn", sklearn.estimators)}


def models_for(
    modalities: tuple[str, ...], *, task: str | None = None
) -> dict[str, ModelSpec]:
    """输入必须满足完整组合。task 可用工作流任务名或更具体的搜索任务名。"""
    inputs = frozenset(modalities)
    models = {}
    for provider, (_, discover) in PROVIDERS.items():
        for name, model in discover().items():
            if inputs != frozenset(model.modalities):
                continue
            if task and task != model.task and task not in model.tasks:
                continue
            check_unique_model(name, provider, models)
            models[name] = model
    return models


def search_catalog():
    """只导出筛选所需的名称。可用的任务和模态由各模型的声明决定。"""
    return {
        "modalities": MODALITIES.copy(),
        "learningModes": LEARNING_MODES.copy(),
        "providers": {key: label for key, (label, _) in PROVIDERS.items()},
        "tasks": {
            **EXECUTION_LABELS,
            **{key: task.label for key, task in TASKS.items()},
        },
        "execution": {key: task.execution for key, task in TASKS.items()},
    }
