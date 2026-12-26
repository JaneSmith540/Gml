"""「训练模型」接收一张表或一份已处理的特征。"""

from package.shared.ml.tasks import task_field

from ..configure.definition import SPEC as CONFIGURE
from ..define.definition import SPEC as DEFINE, algorithm_field

TYPE = "table.Fit@1"
SPEC = {
    "label": "训练模型",
    "description": "用表格或已处理的特征训练模型。接入模型定义时，算法和参数由上游提供。",
    "category": "训练与预测",
    "inputs": {"data": "Frame", "definition": "ModelDefinition"},
    "inputLabels": {"data": "训练数据", "definition": "模型定义"},
    "optionalInputs": ["definition"],
    "accepts": {
        "data": ["Frame", "Prepared"],
        "definition": ["ModelDefinition", "ConfiguredModel"],
    },
    "output": "Fitted",
    "outputLabel": "训练好的模型",
    "outputs": {"fitted": "Fitted", "predictions": "Frame"},
    "defaultOutput": "fitted",
    "outputLabels": {"fitted": "训练好的模型", "predictions": "预测表"},
    "params": {
        "target": {
            "kind": "column",
            "label": "目标列",
            "default": "",
        },
        "exclude": {
            "kind": "text",
            "label": "忽略的列",
            "default": "",
            "help": "输入原表时填写。已接入处理后的特征时，在「处理特征」中选列。",
        },
        "task": task_field(),
        **DEFINE["params"],
        **CONFIGURE["params"],
        "oof_folds": {
            "kind": "int",
            "label": "单表预测折数",
            "default": 5,
            "min": 2,
            "max": 1000,
            "help": "没有单独的验证表时，读取预测表会在当前训练表内做折外预测。已有验证表时沿用原划分。",
        },
    },
    "cache": True,
}


def with_estimators():
    """单块训练拼图和独立的选择拼图使用同一份算法目录。"""
    return {**SPEC, "params": {**SPEC["params"], "algorithm": algorithm_field()}}
