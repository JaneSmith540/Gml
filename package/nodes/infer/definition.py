"""「预测新数据」可以接已有切片，也可以接独立的数据源。"""

TYPE = "table.Infer@1"
SPEC = {
    "label": "预测新数据",
    "description": "用训练好的模型逐行预测。输入表应包含训练时的特征列，目标列可以省略。",
    "category": "训练与预测",
    "inputs": {"data": "Frame", "model": "Fitted"},
    "inputLabels": {"data": "要预测的数据", "model": "训练好的模型"},
    "output": "Frame",
    "outputLabel": "预测结果表",
    "params": {
        "id_column": {
            "kind": "column",
            "default": "",
            "label": "保留的编号列",
            "help": "选择新表中的编号列。留空时保留原行号，首行从 1 开始。",
        }
    },
    "cache": True,
}
