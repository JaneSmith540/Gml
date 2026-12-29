"""保存可直接用于新数据的模型和特征处理规则。"""

from pathlib import Path
from platform import python_version

import polars as pl

from package.shared._error.artifacts import require_type
from package.shared._error.node import importing_sklearn
from package.shared.preprocessing import Preprocessor
from package.shared.training import Fitted

from ..storage import store


def save_model(value: Fitted | Preprocessor, *, directory) -> Path:
    """只保存独立模型或预处理器，不接收训练过程中的数据和预测表。"""
    require_type(
        value,
        (Fitted, Preprocessor),
        "训练好的模型（fit.fitted）或预处理器（prep.rules）",
    )
    return store(
        directory, type(value).__name__, lambda folder: write_model(folder, value)
    )


def write_model(folder: Path, value: Fitted | Preprocessor) -> dict:
    """按当前训练状态写入工件，不重新拟合或触发折外预测。"""
    with importing_sklearn():
        import joblib
        import numpy
        import scipy
        import sklearn

    fitted = isinstance(value, Fitted)
    metadata = {
        "versions": {
            "python": python_version(),
            "scikit-learn": sklearn.__version__,
            "polars": pl.__version__,
            "joblib": joblib.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
        "warning": "加载 joblib 文件可能执行任意代码。请只加载来自可信来源的工件。",
    }
    if fitted and value.task == "forecasting":
        model = value.model
        metadata.update(
            target=model.target,
            train_rows=model.train_rows,
            time_column=model.time_column,
            series_column=model.series_column,
            horizon=model.horizon,
        )
        if model.interval:
            metadata["interval"] = model.interval
        if model.covariate_column:
            metadata["covariate_column"] = model.covariate_column
        if model.algorithm == "SeasonalNaiveForecaster":
            metadata["period"] = model.period
    else:
        rules = value.preprocessor if fitted else value
        joblib.dump(rules, folder / "preprocessor.joblib", compress=3)
        first = rules.steps[0]
        metadata.update(
            task=rules.task,
            target=rules.target,
            train_rows=rules.train_rows,
            features=[*first.numbers, *first.fill],
            feature_names=rules.columns,
            steps=[step.settings for step in rules.steps],
        )
    if fitted:
        joblib.dump(value, folder / "model.joblib", compress=3)
        metadata["model"] = type(value.model).__name__
        metadata["task"] = value.task
        if value.task == "quantile":
            metadata["quantiles"] = value.model.quantiles
        if value.model_id is not None:
            metadata.update(model_id=value.model_id, provider=value.provider)
    return metadata
