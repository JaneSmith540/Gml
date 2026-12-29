"""只从可信目录加载模型。加载 joblib 文件可能执行代码。"""

from pathlib import Path

from package.shared._error.artifacts import loading, require_loaded
from package.shared._error.node import importing_sklearn
from package.shared.forecasting import ForecastModel
from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.training import Fitted

from ..storage import read_json


def _load(root, name):
    with importing_sklearn():
        import joblib

    return joblib.load(root / name)


def _rules(value, root):
    if isinstance(value, Prepared):
        # Prepared 中的训练表可能为空，训练行数以清单为准。
        info = read_json(root / "metadata.json")
        value = Preprocessor(
            value.target, value.steps, info["train_rows"], info["task"]
        )
    require_loaded(isinstance(value, Preprocessor) and bool(value.steps), "预处理器")
    return value


def load_model(folder) -> Fitted:
    """读取可信的本地模型，不重新训练。"""
    with loading("模型"):
        root = Path(folder)
        model = _load(root, "model.joblib")
        require_loaded(isinstance(model, Fitted), "模型")
        if model.task == "forecasting":
            require_loaded(isinstance(model.model, ForecastModel), "时间序列模型")
            return model
        rules = getattr(model, "preprocessor", None)
        if rules is None:
            rules = model.prepared
        return Fitted(
            model.model, model.task, _rules(rules, root), model.model_id, model.provider
        )


def load_preprocessor(folder) -> Preprocessor:
    """读取可信的本地预处理器，不依赖模型文件。"""
    with loading("预处理器"):
        root = Path(folder)
        return _rules(_load(root, "preprocessor.joblib"), root)
