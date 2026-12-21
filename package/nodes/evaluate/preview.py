"""整体指标保留原值，分折表按页显示。"""

from package.shared.table_preview import preview as table_preview

from .execute import Report

_LABELS = {
    "accuracy": "准确率",
    "precision_macro": "宏平均精确率",
    "recall_macro": "宏平均召回率",
    "f1_macro": "宏平均 F1",
    "mae": "平均绝对误差 MAE",
    "rmse": "均方根误差 RMSE",
    "r2": "决定系数 R²",
}


def summary(result: Report) -> str:
    if result.task == "classification":
        return f"准确率 {result.metrics['accuracy']:.2%}"
    return f"均方根误差 {result.metrics['rmse']:.4g}"


def folds_table(result: Report):
    """各折得分在预览和整表导出时使用相同的列名。"""
    return result.folds.rename(
        {k: _LABELS[k] for k in result.folds.columns if k in _LABELS}
    )


def preview(result: Report, offset: int = 0, limit: int = 25) -> dict:
    return {
        "summary": summary(result),
        "task": result.task,
        "metrics": result.metrics.copy(),
        "stats": [{"label": _LABELS[k], "value": v} for k, v in result.metrics.items()],
        "folds": table_preview(folds_table(result), offset, limit),
    }
