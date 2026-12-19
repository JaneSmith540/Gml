"""「划分数据」的两张切片均可继续作为表格使用。"""

TYPE = "table.Split@1"
SPEC = {
    "label": "划分数据",
    "description": "把一张表按行分成两张切片，任一切片都可以继续划分。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "原始表格",
    "output": "Split",
    "outputLabel": "两张数据切片",
    "outputs": {"first": "Frame", "second": "Frame"},
    "outputLabels": {"first": "数据切片一", "second": "数据切片二"},
    "params": {
        "method": {
            "label": "划分方式",
            "kind": "choice",
            "default": "holdout",
            "options": ["holdout"],
            "optionLabels": {"holdout": "按比例划分"},
        },
        "test_size": {
            "label": "切片二的比例",
            "kind": "float",
            "default": 0.2,
            "help": "填 0.2 时，约 20% 的行进入切片二，其余进入切片一。",
        },
        "seed": {
            "label": "随机种子",
            "kind": "int",
            "default": 42,
            "min": 0,
            "max": 2**32 - 1,
            "help": "数据和参数相同时，使用相同的种子可以重现划分结果。",
        },
        "target": {
            "label": "目标列",
            "kind": "column",
            "default": "",
            "help": "留空时随机划分。选择分类目标后，尽量保持两张切片的类别比例。",
        },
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
        "exclude": {
            "label": "移除的列",
            "kind": "text",
            "default": "",
            "help": "两张切片都去掉这些列。多个列名用逗号分隔。",
        },
    },
    "cache": True,
}
