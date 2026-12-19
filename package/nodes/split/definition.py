"""「划分数据」的两张切片均可继续作为表格使用。"""

TYPE = "table.Split@1"
SPEC = {
    "label": "划分数据",
    "description": "按比例、K 折或时间滚动窗口生成两张数据切片。任一切片都可以继续划分。",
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
            "options": ["holdout", "kfold", "time_rolling_window"],
            "optionLabels": {
                "holdout": "按比例划分",
                "kfold": "K 折",
                "time_rolling_window": "时间滚动窗口",
            },
            "help": "时间滚动窗口按输入行序向前移动，请先按时间从早到晚排列。",
        },
        "folds": {
            "label": "折数",
            "kind": "int",
            "default": 5,
            "min": 2,
            "max": 1000,
            "help": "K 折和时间滚动窗口使用此项。时间序列要为第一折预留历史数据。",
        },
        "fold": {
            "label": "当前折",
            "kind": "int",
            "default": 1,
            "min": 1,
            "help": "两张切片同时切换到这一折，折号从 1 开始。",
        },
        "test_size": {
            "label": "切片二的比例",
            "kind": "float",
            "default": 0.2,
            "help": "仅按比例划分时使用。填 0.2 时，约 20% 的行进入切片二。",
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
            "help": "按比例或 K 折划分时，选择分类目标可保留类别比例。留空时不分层。时间窗口始终按行序划分。",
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
