"""组合模型只接受已登记的基础模型名称。每次构造时创建独立实例。"""

from functools import cache

from ..._error.node import importing_sklearn

_CLASSIFIERS = (
    "LogisticRegression",
    "DecisionTreeClassifier",
    "RandomForestClassifier",
)
_REGRESSORS = ("Ridge", "DecisionTreeRegressor", "RandomForestRegressor")
_PAIRS = {
    "StackingClassifier",
    "StackingRegressor",
    "VotingClassifier",
    "VotingRegressor",
}
_CHOICES = {
    **dict.fromkeys(
        (
            "ClassifierChain",
            "FixedThresholdClassifier",
            "MultiOutputClassifier",
            "OneVsOneClassifier",
            "OneVsRestClassifier",
            "OutputCodeClassifier",
            "SelfTrainingClassifier",
            "StackingClassifier",
            "TunedThresholdClassifierCV",
            "VotingClassifier",
        ),
        _CLASSIFIERS,
    ),
    **dict.fromkeys(
        (
            "MultiOutputRegressor",
            "RegressorChain",
            "StackingRegressor",
            "VotingRegressor",
        ),
        _REGRESSORS,
    ),
}


def base_fields(name):
    """提供与训练时一致的可选值、顺序和默认值。"""
    choices = _CHOICES.get(name)
    if not choices:
        return {}
    fields = {"base_model": {"default": choices[0], "choices": list(choices)}}
    if name in _PAIRS:
        fields["second_model"] = {"default": choices[1], "choices": list(choices)}
    return fields


@cache
def _constructors():
    with importing_sklearn():
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    return {
        cls.__name__: cls
        for cls in (
            LogisticRegression,
            DecisionTreeClassifier,
            RandomForestClassifier,
            Ridge,
            DecisionTreeRegressor,
            RandomForestRegressor,
        )
    }


def base_arguments(name, options, *, seed=None):
    """提取已校验的选项，剩余参数继续交给外层模型。"""
    models = []
    for key, field in base_fields(name).items():
        selected = options.pop(key, field["default"])
        constructor = _constructors()[selected]
        params = {"random_state": seed}
        if selected == "LogisticRegression":
            params["max_iter"] = 1000
        models.append((key, constructor(**params)))
    if len(models) == 2:
        return {"estimators": models}
    if models:
        return {"estimator": models[0][1]}
    return {}
