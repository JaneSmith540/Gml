"""「评估模型」可使用已有预测结果，也可接入用户自己的表。"""

from package.shared.ml.tasks import task_field

TYPE = "table.Evaluate@1"
SPEC = {
    "label": "评估模型",
    "description": "逐行比较实际值和预测值。表中含有「折号」时，也显示每一折的指标。",
    "category": "评估",
    "inputs": {"data": "Frame"},
    "inputLabel": "含实际值和预测值的表格",
    "output": "Report",
    "outputLabel": "评估结果",
    "params": {
        "task": task_field(),
        "actual": {"label": "实际值列", "kind": "column", "default": "实际值"},
        "predicted": {
            "label": "预测值列",
            "kind": "column",
            "default": "预测值",
            "help": "分位数回归默认评估全部分位数，也可以选一列单独评估。多标签分类和多目标回归默认评估全部目标列。",
        },
    },
    "cache": True,
}
