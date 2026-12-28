"""只用模型携带的摘要预览训练规模，不读取样本。"""

import polars as pl

from package.shared import table_preview
from package.shared.ml.tasks import EXECUTION_LABELS, TASKS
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
    task = EXECUTION_LABELS[result.task]
    if isinstance(result, TrainingResult) and result.requested_task in TASKS:
        task = TASKS[result.requested_task].label
    return f"{task} · {result.model_id or type(result.model).__name__} · {len(_rules(result).columns)} 个特征"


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
