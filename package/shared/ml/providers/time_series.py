"""内置时间序列模型按时间和序列标识读取历史，保留预测步数。"""

from dataclasses import dataclass
from functools import cache

from ..._error.forecasting import INTERVALS, MAX_ROWS, check_forecast_options
from ...forecasting import ForecastModel, fit_forecast
from ..specs import ModelSpec


@dataclass(frozen=True)
class ForecastRequest:
    target: str
    time_column: str
    series_column: str
    horizon: int
    covariate_column: str = ""


@dataclass(frozen=True)
class _Options:
    algorithm: str
    kwargs: dict


class ForecastExecution:
    def fields(self, spec):
        fields = {}
        if "period" in spec.parameters:
            fields["period"] = {
                "default": 7,
                "number": "int",
                "min": 1,
                "max": MAX_ROWS,
            }
        fields["interval"] = {"default": None, "choices": list(INTERVALS)}
        return fields

    def create(self, spec, *, algorithm, seed, max_depth, kwargs):
        check_forecast_options(algorithm, kwargs)
        return _Options(algorithm, kwargs)

    def fit(self, model, x, y: ForecastRequest):
        return fit_forecast(
            x,
            target=y.target,
            time_column=y.time_column,
            series_column=y.series_column,
            covariate_column=y.covariate_column,
            horizon=y.horizon,
            algorithm=model.algorithm,
            kwargs=model.kwargs,
        )

    def refit(self, model, x, y):
        kwargs = (
            {"period": model.period}
            if model.algorithm == "SeasonalNaiveForecaster"
            else {}
        )
        if model.interval:
            kwargs["interval"] = model.interval
        return self.fit(_Options(model.algorithm, kwargs), x, y)


@cache
def estimators():
    execution = ForecastExecution()
    models = {}
    for name, label, aliases, parameters in (
        ("NaiveForecaster", "末值预测", ("朴素预测", "最后值", "naive"), ()),
        (
            "SeasonalNaiveForecaster",
            "季节朴素预测",
            ("周期", "季节性", "seasonal"),
            ("period",),
        ),
        ("DriftForecaster", "漂移预测", ("趋势", "drift"), ()),
    ):
        models[name] = ModelSpec(
            cls=ForecastModel,
            execution=execution,
            task="forecasting",
            parameters=frozenset((*parameters, "interval")),
            label=label,
            aliases=aliases,
            group="时间序列",
            provider="gml",
            learning_mode="supervised",
            modalities=("time_series",),
            tasks=("forecasting",),
        )
    return models
