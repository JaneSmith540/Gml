"""方法名唯一确定任务，工作流只保存用户选择的方法和参数。"""

from .registry import OPERATIONS, TASKS

TYPE = "table.SklearnOperation@1"
SPEC = {
    "label": "算法处理",
    "description": f"在当前表上运行 sklearn 算法，支持{'、'.join(TASKS.values())}等。可按算法名搜索。需要独立验证时，请先划分数据。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "输入表",
    "output": "Frame",
    "outputLabel": "处理结果",
    "params": {
        "method": {
            "kind": "choice",
            "label": "算法",
            "default": "KMeans",
            "options": list(OPERATIONS),
            "optionLabels": {name: op["label"] for name, op in OPERATIONS.items()},
            "tasks": TASKS,
            "operations": OPERATIONS,
        },
        "target": {
            "kind": "column",
            "label": "目标列",
            "default": "",
            "help": "默认沿用上游目标列或 target 列。目标列不参加特征计算。",
        },
        "exclude": {
            "kind": "text",
            "label": "忽略的列",
            "default": "",
            "help": "忽略编号等不参与计算的列，多个列名用逗号分隔。",
        },
        "kwargs": {"kind": "kwargs", "label": "算法参数", "default": {}},
    },
    "cache": True,
}
