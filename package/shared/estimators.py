"""按需发现适用于单目标表格的 sklearn 分类器和回归器。"""

from dataclasses import dataclass
from functools import cache
from inspect import Parameter, signature

from ._error.node import importing_sklearn


@dataclass(frozen=True)
class Estimator:
    cls: type
    task: str
    parameters: frozenset[str]


# 这些模型的构造签名允许省略参数，实际使用时还需要额外配置。
_SKIP = {
    "ClassifierChain",
    "RegressorChain",
    "SelfTrainingClassifier",  # 需要基模型
    "LabelPropagation",
    "LabelSpreading",  # 将 -1 视为未标注样本
    "CCA",
    "PLSCanonical",  # 默认成分数超过单目标允许的上限
    "RadiusNeighborsClassifier",
    "RadiusNeighborsRegressor",  # 邻域可能为空
    "PassiveAggressiveClassifier",
    "PassiveAggressiveRegressor",  # 1.8 已弃用
}


@cache
def estimators() -> dict[str, Estimator]:
    """每个进程只扫描一次。缓存类和参数名，每次训练单独创建模型。"""
    with importing_sklearn():
        from sklearn.utils import get_tags
        from sklearn.utils.discovery import all_estimators

    models = {}
    tasks = {"classifier": "classification", "regressor": "regression"}
    for name, cls in all_estimators(type_filter=list(tasks)):
        params = signature(cls).parameters
        if name in _SKIP or any(p.default is Parameter.empty for p in params.values()):
            continue
        tags = get_tags(cls())
        # 默认标准化会产生负数，回归目标也可以为负。
        if (
            tags.input_tags.two_d_array
            and tags.target_tags.single_output
            and not tags.input_tags.positive_only
            and not tags.target_tags.positive_only
            and tags.estimator_type in tasks
            and callable(getattr(cls, "predict", None))
        ):
            models[name] = Estimator(cls, tasks[tags.estimator_type], frozenset(params))
    return models
