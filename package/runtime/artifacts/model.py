"""保存可直接用于新数据的模型和特征处理规则。"""

from dataclasses import replace
from pathlib import Path
from platform import python_version

import polars as pl

from package.shared._error.node import importing_sklearn
from package.shared.preprocessing import Prepared
from package.shared.training import Fitted


def write_model(folder: Path, value: Fitted | Prepared) -> dict:
    """按当前训练状态写入工件，不重新拟合或触发折外预测。"""
    with importing_sklearn():
        import joblib
        import numpy
        import scipy
        import sklearn

    fitted = isinstance(value, Fitted)
    prepared = value.prepared if fitted else value
    # 保留转换步骤和输出表头，断开原始行、验证表与分折数据的引用。
    rules = replace(
        prepared,
        data=pl.DataFrame(),
        other=None,
        train=pl.DataFrame(schema=prepared.train.schema),
        valid=None,
    )
    joblib.dump(rules, folder / "preprocessor.joblib", compress=3)
    first = rules.steps[0]
    metadata = {
        "task": getattr(prepared.data, "task", "auto"),
        "target": rules.target,
        "train_rows": prepared.train.height,
        "features": [*first.numbers, *first.fill],
        "feature_names": rules.train.columns,
        "steps": [step.settings for step in rules.steps],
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
    if fitted:
        # 从数据类字段重新构建模型，不带上已缓存的逐行预测表。
        model = replace(value, prepared=rules)
        joblib.dump(model, folder / "model.joblib", compress=3)
        metadata["model"] = type(model.model).__name__
        metadata["task"] = model.task
    return metadata
