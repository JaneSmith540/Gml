"""按任务确定训练数据和模型，按需生成预测表。"""

from dataclasses import dataclass, replace
from functools import cached_property

from ._error import prediction, train as checks
from ._error.missing import explain_missing
from ._error.model_options import check_definition, using_definition
from ._error.node import importing_sklearn
from .ml.providers.time_series import ForecastRequest
from .ml.registry import ALIASES, models_for, resolve_training_input
from .ml.tasks import MULTI_TARGET_TASKS, TRAINING_TASKS
from .model_options import ModelDefinition
from .validation import predictions
from .preprocessing import (
    Prepared,
    Preprocessor,
    prepare,
    prepare_images,
    prepare_text,
    prepare_image_text,
)
from .tasks import task_for


@dataclass(eq=False)
class Fitted:
    """可独立用于新表的模型。验证数据和折外预测归本次训练持有。"""

    model: object
    task: str
    preprocessor: Preprocessor | None
    # 早期工件没有登记来源，仍可直接使用所保存的模型预测。
    model_id: str | None = None
    provider: str | None = None

    def _checked_features(self, transformed):
        features = transformed.to_numpy()
        checks.check_features(self.provider, self.model, features)
        return features

    def prediction_features(self, frame):
        return self._checked_features(self.preprocessor.transform(frame))

    def predict_with_features(self, frame):
        """直接预测和生成预测表共用转换后的特征，报错时无需再转换一次。"""
        transformed = self.preprocessor.transform(frame)
        with explain_missing(
            self.model_id or type(self.model).__name__,
            transformed,
            "预测",
            prepared=self.preprocessor,
        ):
            features = self._checked_features(transformed)
            return features, self.model.predict(features)

    def predict(self, frame):
        prediction.check_inputs(frame, self, "")
        if self.task == "forecasting":
            with importing_sklearn():
                import numpy as np

            return np.asarray(self.model.forecast(frame)["预测值"])
        with prediction.predicting():
            return self.predict_with_features(frame)[1]


@dataclass(eq=False)
class _HistoryInput:
    """保留原始时间坐标。分折时只换行，不把时间列编码成表格特征。"""

    data: object
    other: object
    request: ForecastRequest

    @property
    def target(self):
        return self.request.target

    def refit(self, data, other):
        return replace(self, data=data, other=other)


def _training_arrays(prepared, task):
    if isinstance(prepared, _HistoryInput):
        return prepared.data, prepared.request
    return prepared.train, checks.check_labels(prepared, task)


@dataclass(eq=False)
class TrainingResult:
    """一次训练的上下文。取出独立模型后，可以释放这份上下文。"""

    prepared: Prepared | _HistoryInput
    model: object
    task: str
    model_id: str
    provider: str
    seed: int = 42
    oof_folds: int = 5
    definition: ModelDefinition | None = None
    requested_task: str = "auto"
    modalities: tuple[str, ...] = ("tabular",)

    @cached_property
    def fitted(self) -> Fitted:
        return Fitted(
            self.model,
            self.task,
            self.prepared.rules if isinstance(self.prepared, Prepared) else None,
            self.model_id,
            self.provider,
        )

    @cached_property
    def predictions(self):
        """只取模型或预测新数据时，无需生成验证表。"""
        return predictions(self)

    def refit(self, data, other):
        """重新拟合每个处理步骤和模型，保留参数，丢弃已学到的状态。"""
        prepared = self.prepared.refit(data, other)
        x, y = _training_arrays(prepared, self.task)
        spec = _checked_spec(
            self.model_id,
            self.task,
            y,
            requested_task=self.requested_task,
            modalities=self.modalities,
            provider=self.provider,
            refit=True,
        )
        with (
            checks.fitting(self.model_id),
            explain_missing(self.model_id, x, "训练", prepared=prepared),
        ):
            model = spec.execution.refit(self.model, x, y)
        return replace(self, prepared=prepared, model=model)


def _checked_spec(
    name, task, y, *, requested_task, modalities, provider=None, refit=False
):
    # 首次训练核对手选任务。重训时各折可能缺少某类，按该折实际类别检查模型能力。
    target_task = checks.check_classes(
        y, task, None if refit else requested_task, name=name
    )
    spec = models_for(modalities).get(name)
    checks.check_algorithm(name, spec, task, target_task, provider=provider)
    # 一个模型可用于多种任务，只在本次训练中切换执行方式。
    return spec if spec.task == task else replace(spec, task=task)


def train(
    data,
    definition: ModelDefinition | None = None,
    *,
    other=None,
    target="",
    task="auto",
    modalities=None,
    algorithm=None,
    text_column="",
    image_column="",
    time_column="",
    series_column="",
    covariate_column="",
    horizon=1,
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
    checks.check_options(
        "linear" if algorithm is None else algorithm,
        seed,
        max_depth,
        task,
        target,
        kwargs,
    )
    requested_task = task
    task, modalities, default = resolve_training_input(task, modalities)
    if algorithm is None:
        algorithm = default
    raw = modalities != ("tabular",)
    if isinstance(data, Prepared):
        checks.check_prepared(data, target, "" if raw else exclude, other)
        if raw:
            if other is None:
                other = data.other
            data, target = data.data, data.target
    if modalities == ("image", "text"):
        prepared = prepare_image_text(
            data,
            other,
            target=target,
            image_column=image_column,
            text_column=text_column,
        )
    elif modalities == ("text",):
        prepared = prepare_text(data, other, target=target, text_column=text_column)
    elif modalities == ("image",):
        prepared = prepare_images(data, other, target=target, image_column=image_column)
    elif task == "forecasting":
        target = target or getattr(data, "target", "") or "target"
        request = ForecastRequest(
            target, time_column, series_column, horizon, covariate_column
        )
        prepared = _HistoryInput(data, other, request)
    elif isinstance(data, Prepared):
        prepared = (
            data
            if other is None
            else replace(data, other=other, valid=data.transform(other))
        )
    else:
        prepared = prepare(data, other, target=target, exclude=exclude)
    x, y = _training_arrays(prepared, task)
    task = TRAINING_TASKS.get(task, task)
    if task not in MULTI_TARGET_TASKS and task != "forecasting":
        if task == "auto" and getattr(prepared.data, "target", "") == prepared.target:
            task = getattr(prepared.data, "task", "auto")
        task = task_for(y, task)
    # 快捷名称只在首次训练时解析一次。逐折训练始终使用同一个注册项。
    with using_definition(definition):
        model_id = checks.resolve_algorithm(algorithm, task, ALIASES)
        spec = _checked_spec(
            model_id, task, y, requested_task=requested_task, modalities=modalities
        )
        with checks.fitting(model_id):
            model = spec.execution.create(
                spec, algorithm=algorithm, seed=seed, max_depth=max_depth, kwargs=kwargs
            )
            with explain_missing(model_id, x, "训练", prepared=prepared):
                model = spec.execution.fit(model, x, y)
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
        modalities=modalities,
    )
