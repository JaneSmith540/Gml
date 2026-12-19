"""以相同的参数训练一份表格或已经处理的特征。"""

from dataclasses import dataclass
from functools import cached_property

from ._error import train as checks
from ._error.node import importing_sklearn
from .prediction import validation_rows
from .preprocessing import Prepared, prepare
from .tasks import task_for


@dataclass(eq=False)
class Fitted:
    prepared: Prepared
    model: object
    task: str

    @property
    def fitted(self):
        return self

    @cached_property
    def predictions(self):
        """只取模型或预测新数据时，无需生成验证表。"""
        return validation_rows(self)


def _estimator(algorithm, task, max_depth, seed):
    with importing_sklearn():
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    classification = task == "classification"
    if algorithm == "linear":
        return (
            LogisticRegression(max_iter=1000, random_state=seed)
            if classification
            else LinearRegression()
        )
    if algorithm == "tree":
        estimator = DecisionTreeClassifier if classification else DecisionTreeRegressor
    else:
        estimator = RandomForestClassifier if classification else RandomForestRegressor
    return estimator(max_depth=max_depth, random_state=seed)


def train(
    data,
    *,
    target="",
    task="auto",
    algorithm="linear",
    max_depth=6,
    seed=42,
    exclude="",
    kwargs=None,
) -> Fitted:
    """训练只接收一份输入。未处理的表使用默认的填补、编码和缩放规则。"""
    kwargs = {} if kwargs is None else kwargs
    checks.check_options(algorithm, seed, max_depth, task, target, kwargs)
    if isinstance(data, Prepared):
        checks.check_prepared(data, target, exclude)
        prepared = data
    else:
        prepared = prepare(data, target=target, exclude=exclude)
    y = checks.check_labels(prepared)
    if task == "auto" and getattr(prepared.data, "target", "") == prepared.target:
        task = getattr(prepared.data, "task", "auto")
    task = task_for(y, task)
    checks.check_classes(y, task)
    model = _estimator(algorithm, task, max_depth, seed)
    checks.check_kwargs(model, kwargs)
    with checks.fitting(algorithm):
        model.set_params(**kwargs)
        model.fit(prepared.train.to_numpy(), y.to_numpy())
    return Fitted(prepared, model, task)
