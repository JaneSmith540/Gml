"""「评估模型」可使用已有预测结果，也可接入用户自己的表。"""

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
        "task": {
            "label": "预测任务",
            "kind": "choice",
            "default": "auto",
            "options": ["auto", "classification", "regression"],
            "optionLabels": {
                "auto": "自动判断",
                "classification": "分类",
                "regression": "回归",
            },
        },
        "actual": {"label": "实际值列", "kind": "column", "default": "实际值"},
        "predicted": {"label": "预测值列", "kind": "column", "default": "预测值"},
    },
    "cache": True,
}
