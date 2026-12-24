"""以相同的参数训练一份表格或已经处理的特征。"""

from dataclasses import dataclass
from functools import cached_property

from ._error import prediction, train as checks
from ._error.node import importing_sklearn
from .ml.registry import models_for
from .validation import predictions
from .preprocessing import Prepared, Preprocessor, prepare
from .tasks import task_for


@dataclass(eq=False)
class Fitted:
    """可独立用于新表的模型。验证数据和折外预测归本次训练持有。"""

    model: object
    task: str
    preprocessor: Preprocessor

    def predict(self, frame):
        prediction.check_inputs(frame, self, "")
        with prediction.predicting():
            features = self.preprocessor.transform(frame)
            return self.model.predict(features.to_numpy())


@dataclass(eq=False)
class TrainingResult:
    """一次训练的上下文。取出独立模型后，可以释放这份上下文。"""

    prepared: Prepared
    model: object
    task: str
    seed: int = 42
    oof_folds: int = 5

    @cached_property
    def fitted(self) -> Fitted:
        return Fitted(self.model, self.task, self.prepared.rules)

    @cached_property
    def predictions(self):
        """只取模型或预测新数据时，无需生成验证表。"""
        return predictions(self)

    def refit(self, data, other):
        """重新拟合每个处理步骤和模型，保留参数，丢弃已学到的状态。"""
        with importing_sklearn():
            from sklearn.base import clone

        prepared = self.prepared.refit(data, other)
        y = checks.check_labels(prepared)
        name = type(self.model).__name__
        _checked_spec(name, self.task, y)
        with checks.fitting(name):
            model = clone(self.model)
            model.fit(prepared.train.to_numpy(), y.to_numpy())
        return TrainingResult(prepared, model, self.task, self.seed, self.oof_folds)


# 保留已有工作流中随任务选择模型的三个名称。
LINEAR_ITERATIONS = 1000
ALIASES = {
    "classification": {
        "linear": "LogisticRegression",
        "tree": "DecisionTreeClassifier",
        "forest": "RandomForestClassifier",
    },
    "regression": {
        "linear": "LinearRegression",
        "tree": "DecisionTreeRegressor",
        "forest": "RandomForestRegressor",
    },
}


def _checked_spec(name, task, y):
    # 不同折的训练数据可能包含不同数量的类别。
    target_task = checks.check_classes(y, task)
    spec = models_for(("tabular",)).get(name)
    checks.check_algorithm(name, spec, task, target_task)
    return spec


def _estimator(algorithm, task, y, max_depth, seed):
    name = ALIASES[task].get(algorithm, algorithm)
    spec = _checked_spec(name, task, y)
    options = {}
    if "random_state" in spec.parameters:
        options["random_state"] = seed
    if "max_depth" in spec.parameters:
        options["max_depth"] = max_depth
    if algorithm == "linear" and task == "classification":
        options["max_iter"] = LINEAR_ITERATIONS
    return spec.cls(**options)


def train(
    data,
    *,
    target="",
    task="auto",
    algorithm="linear",
    max_depth=6,
    seed=42,
    exclude="",
    oof_folds=5,
    kwargs=None,
) -> TrainingResult:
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
    model = _estimator(algorithm, task, y, max_depth, seed)
    checks.check_kwargs(model, kwargs)
    with checks.fitting(algorithm):
        model.set_params(**kwargs)
        model.fit(prepared.train.to_numpy(), y.to_numpy())
    return TrainingResult(prepared, model, task, seed, oof_folds)
