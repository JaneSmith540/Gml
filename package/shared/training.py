"""以相同的参数训练一份表格或已经处理的特征。"""

from dataclasses import dataclass, replace
from functools import cached_property

from ._error import prediction, train as checks
from ._error.model_options import check_definition, using_definition
from .ml.registry import ALIASES, models_for
from .ml.tasks import MULTI_TARGET_TASKS, TRAINING_TASKS
from .model_options import ModelDefinition
from .validation import predictions
from .preprocessing import Prepared, Preprocessor, prepare
from .tasks import task_for


@dataclass(eq=False)
class Fitted:
    """可独立用于新表的模型。验证数据和折外预测归本次训练持有。"""

    model: object
    task: str
    preprocessor: Preprocessor
    # 早期工件没有登记来源，仍可直接使用所保存的模型预测。
    model_id: str | None = None
    provider: str | None = None

    def prediction_features(self, frame):
        """直接预测和生成预测表都要检查新数据经过转换后的特征。"""
        features = self.preprocessor.transform(frame).to_numpy()
        checks.check_features(self.provider, self.model, features)
        return features

    def predict(self, frame):
        prediction.check_inputs(frame, self, "")
        with prediction.predicting():
            return self.model.predict(self.prediction_features(frame))


@dataclass(eq=False)
class TrainingResult:
    """一次训练的上下文。取出独立模型后，可以释放这份上下文。"""

    prepared: Prepared
    model: object
    task: str
    model_id: str
    provider: str
    seed: int = 42
    oof_folds: int = 5
    definition: ModelDefinition | None = None
    requested_task: str = "auto"

    @cached_property
    def fitted(self) -> Fitted:
        return Fitted(
            self.model, self.task, self.prepared.rules, self.model_id, self.provider
        )

    @cached_property
    def predictions(self):
        """只取模型或预测新数据时，无需生成验证表。"""
        return predictions(self)

    def refit(self, data, other):
        """重新拟合每个处理步骤和模型，保留参数，丢弃已学到的状态。"""
        prepared = self.prepared.refit(data, other)
        y = checks.check_labels(prepared, self.task)
        spec = _checked_spec(self.model_id, self.task, y, provider=self.provider)
        with checks.fitting(self.model_id):
            model = spec.execution.refit(self.model, prepared.train, y)
        return replace(self, prepared=prepared, model=model)


def _checked_spec(name, task, y, *, provider=None, requested_task=None):
    # 首次训练核对手选任务。重训时各折可能缺少某类，按该折实际类别检查模型能力。
    target_task = checks.check_classes(y, task, requested_task)
    spec = models_for(("tabular",)).get(name)
    checks.check_algorithm(name, spec, task, target_task, provider=provider)
    # 一个模型可用于多种任务，只在本次训练中切换执行方式。
    return spec if spec.task == task else replace(spec, task=task)


def train(
    data,
    definition: ModelDefinition | None = None,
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
    """有上游定义时只按该定义创建模型。目标列、任务和验证选项仍由训练入口决定。"""
    if definition is not None:
        check_definition(definition)
        algorithm, kwargs = definition.algorithm, definition.kwargs
        seed, max_depth = definition.seed, definition.max_depth
    kwargs = {} if kwargs is None else kwargs
    checks.check_options(algorithm, seed, max_depth, task, target, kwargs)
    if isinstance(data, Prepared):
        checks.check_prepared(data, target, exclude)
        prepared = data
    else:
        prepared = prepare(data, target=target, exclude=exclude)
    y = checks.check_labels(prepared, task)
    requested_task = task
    task = TRAINING_TASKS.get(task, task)
    if task not in MULTI_TARGET_TASKS:
        if task == "auto" and getattr(prepared.data, "target", "") == prepared.target:
            task = getattr(prepared.data, "task", "auto")
        task = task_for(y, task)
    # 快捷名称只在首次训练时解析一次。逐折训练始终使用同一个注册项。
    with using_definition(definition):
        model_id = checks.resolve_algorithm(algorithm, task, ALIASES)
        spec = _checked_spec(model_id, task, y, requested_task=requested_task)
        with checks.fitting(model_id):
            model = spec.execution.create(
                spec, algorithm=algorithm, seed=seed, max_depth=max_depth, kwargs=kwargs
            )
            model = spec.execution.fit(model, prepared.train, y)
    return TrainingResult(
        prepared,
        model,
        task,
        model_id,
        spec.provider,
        seed=seed,
        oof_folds=oof_folds,
        definition=definition,
        requested_task=requested_task,
    )
