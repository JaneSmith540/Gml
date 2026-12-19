"""验证时只需选择已训练的模型。"""

TYPE = "table.Predict@1"
SPEC = {
    "label": "预测验证集",
    "description": "对「处理特征」接入的第二张表逐行预测，保留原行号、实际值和预测值。",
    "category": "训练与预测",
    "inputs": {"data": "Fitted"},
    "inputLabel": "训练好的模型",
    "output": "Frame",
    "outputLabel": "逐行预测",
    "params": {},
    "cache": True,
}
