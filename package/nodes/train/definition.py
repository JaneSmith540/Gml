"""「训练模型」接收一张表或一份已处理的特征。"""

from package.shared.ml.tasks import task_field

from ..define.definition import SPEC as DEFINE, algorithm_field

TYPE = "table.Fit@1"
SPEC = {
    "label": "训练模型",
    "description": "训练表格、时间序列、文本、图像或图文模型。可直接接入验证数据。接入模型定义时，算法和参数由上游提供。",
    "category": "训练与预测",
    "inputs": {"data": "Frame", "other": "Frame", "definition": "ModelDefinition"},
    "inputLabels": {"data": "训练数据", "other": "验证数据", "definition": "模型定义"},
    "optionalInputs": ["other", "definition"],
    "accepts": {"data": ["Frame", "Prepared"]},
    "output": "Fitted",
    "outputLabel": "训练好的模型",
    "outputs": {"fitted": "Fitted", "predictions": "Frame"},
    "defaultOutput": "fitted",
    "outputLabels": {"fitted": "训练好的模型", "predictions": "预测表"},
    "params": {
        "task": task_field(training=True),
        "modalities": {
            "kind": "modalities",
            "label": "输入模态",
            "default": None,
            "help": "按模型实际读取的列选择一种或多种输入。",
        },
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
        "text_column": {
            "kind": "column",
            "label": "文本列",
            "default": "",
            "optionLabels": {"": "选择文本列"},
            "help": "选择原表中的一列非空文本。同时使用图文时，每行文字应与同一行的图片对应。",
        },
        "image_column": {
            "kind": "column",
            "label": "图片列",
            "default": "",
            "optionLabels": {"": "选择图片列"},
            "help": "选择保存 JPEG 或 PNG 内容的列，例如图片 ZIP 中的「图片」列。",
        },
        "time_column": {
            "kind": "column",
            "label": "时间列",
            "default": "",
            "optionLabels": {"": "选择时间列"},
            "help": "每条序列按时间升序排列，间隔固定。支持整数和日期。",
        },
        "series_column": {
            "kind": "column",
            "label": "序列标识列",
            "default": "",
            "optionLabels": {"": "单条序列"},
            "help": "多条序列时选择门店等标识列，各组独立预测。",
        },
        "covariate_column": {
            "kind": "column",
            "label": "已知协变量列",
            "default": "",
            "optionLabels": {"": "不使用"},
            "help": "选择预测时已知的数值列，例如用 0 和 1 表示是否促销。历史表和未来表都要有这一列。",
        },
        "horizon": {
            "kind": "int",
            "label": "预测步数",
            "default": 1,
            "min": 1,
            "max": 1000000,
            "help": "每条序列向未来预测的步数。例如，日销量预测 7 步就是预测未来 7 天。",
        },
        **DEFINE["params"],
        "oof_folds": {
            "kind": "int",
            "label": "单表预测折数",
            "default": 5,
            "min": 2,
            "max": 1000,
            "help": "表格、文本和图像模型没有验证表时，读取预测表会在当前训练表内做折外预测。已有验证表时沿用原划分。",
        },
    },
    "cache": True,
}


def with_estimators(*, include_tabular=True):
    """「训练模型」与「定义模型」共用算法目录。"""
    return {
        **SPEC,
        "params": {
            **SPEC["params"],
            "algorithm": algorithm_field(include_tabular=include_tabular),
        },
    }
