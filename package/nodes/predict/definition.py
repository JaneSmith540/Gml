"""验证时只需选择已训练的模型。"""

TYPE = "table.Predict@1"
SPEC = {
    "label": "预测验证集",
    "description": "按已有划分生成验证预测。没有验证表时，对当前训练表生成折外预测。",
    "category": "训练与预测",
    "inputs": {"data": "Fitted"},
    "inputLabel": "训练好的模型",
    "output": "Frame",
    "outputLabel": "逐行预测",
    "params": {},
    "cache": True,
}
