"""只用模型携带的摘要预览训练规模，不读取样本。"""

import polars as pl

from package.shared import table_preview
from package.shared.ml.tasks import task_label
from package.shared.training import TrainingResult


def _rules(result):
    return (
        result.fitted.preprocessor
        if isinstance(result, TrainingResult)
        else result.preprocessor
    )


def summary(result):
    if isinstance(result, pl.DataFrame):
        return table_preview.summary(result)
    rules = _rules(result)
    selected = getattr(result, "requested_task", "auto")
    task = task_label(result.task if selected == "auto" else selected)
    if result.task == "quantile":
        task += f"（{'、'.join(map(str, result.model.quantiles))}）"
    elif result.task == "multilabel":
        task += f"（{len(rules.target)} 个标签）"
    elif result.task == "multioutput":
        task += f"（{len(rules.target)} 个目标）"
    return f"{task} · {result.model_id or type(result.model).__name__} · {len(rules.columns)} 个特征"


def preview(result, offset=0, limit=25):
    if isinstance(result, pl.DataFrame):
        return table_preview.preview(result, offset, limit)
    rules = _rules(result)
    return {
        "summary": summary(result),
        "model": result.model_id or type(result.model).__name__,
        "task": result.task,
        "target": rules.target,
        "rows": rules.train_rows,
        "columns": rules.columns,
    }
