"""按输入组合查询模型。画布和训练读取相同的声明。"""

from importlib.util import find_spec

from .._error.tasks import check_unique_model
from .modalities import MODALITIES
from .providers import sklearn, time_series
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
PROVIDERS = {
    "sklearn": ("scikit-learn", sklearn.estimators),
    "gml": ("GML", time_series.estimators),
}


def models_for(
    modalities: tuple[str, ...], *, task: str | None = None
) -> dict[str, ModelSpec]:
    """输入必须满足完整组合。task 可用工作流任务名或更具体的搜索任务名。"""
    return _matching({frozenset(modalities)}, task)


def training_models(*, include_tabular=True):
    """定义模型和搜索可跨场景浏览，实际拟合仍要求模态完全一致。"""
    inputs = {frozenset({"time_series"})}
    if include_tabular:
        inputs.add(frozenset({"tabular"}))
    return _matching(inputs, None)


def _matching(inputs, task):
    models = {}
    for provider, (_, discover) in PROVIDERS.items():
        if discover is sklearn.estimators and (
            frozenset({"tabular"}) not in inputs or not find_spec("sklearn")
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
        "modalities": MODALITIES.copy(),
        "learningModes": LEARNING_MODES.copy(),
        "providers": {key: label for key, (label, _) in PROVIDERS.items()},
        "tasks": {
            **EXECUTION_LABELS,
            **{key: task.label for key, task in TASKS.items()},
        },
        "execution": {key: task.execution for key, task in TASKS.items()},
    }
