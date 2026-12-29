"""验证数据由训练步骤提供，独立模型只负责预测新表。"""

TYPE = "table.Predict@1"
SPEC = {
    "label": "预测验证集",
    "description": "按已有划分生成验证预测。没有验证表时，表格模型生成折外预测，时间序列模型预测未来。",
    "category": "训练与预测",
    "inputs": {"data": "Frame"},
    "inputLabel": "验证预测表",
    "output": "Frame",
    "outputLabel": "逐行预测",
    "params": {},
    "cache": True,
}
