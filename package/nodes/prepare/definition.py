"""声明两份输入分别如何使用。"""

TYPE = "table.Prepare@1"
SPEC = {
    "label": "处理特征",
    "description": "只用第一张表学习填补、独热编码和缩放规则。第二张表可留空。",
    "category": "数据处理",
    "inputs": {"data": "Frame", "other": "Frame"},
    "inputLabels": {"data": "学习规则的数据", "other": "按相同规则处理的数据"},
    "optionalInputs": ["other"],
    "accepts": {"data": ["Frame", "Prepared"]},
    "output": "Prepared",
    "outputs": {"prepared": "Prepared", "rules": "Preprocessor"},
    "defaultOutput": "prepared",
    "outputLabels": {"prepared": "处理后的特征", "rules": "已学到的处理规则"},
    "outputLabel": "处理后的特征",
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
            "help": "填写不参与计算的列，例如编号。多个列名用逗号分隔。",
        },
        "numeric": {
            "kind": "choice",
            "label": "数值列填补",
            "default": "median",
            "options": ["median", "mean", "zero", "keep"],
            "optionLabels": {
                "median": "中位数",
                "mean": "平均数",
                "zero": "填 0",
                "keep": "不填补",
            },
            "help": "选择「不填补」会保留缺失值。部分模型需要先填补缺失值。",
        },
        "categorical": {
            "kind": "choice",
            "label": "类别列填补",
            "default": "most_frequent",
            "options": ["most_frequent", "constant", "keep"],
            "optionLabels": {
                "most_frequent": "最常见的类别",
                "constant": "单独作为一类",
                "keep": "无",
            },
            "help": "选择「无」会保留缺失值，对应的独热编码列也会留空。",
        },
        "standardize": {"kind": "bool", "label": "标准化数值", "default": True},
        "minmax": {
            "kind": "bool",
            "label": "缩放数值到 0 至 1",
            "default": False,
            "help": "开启时替代标准化。第二张表的值可能超出此范围。",
        },
        "formula": {
            "kind": "text",
            "label": "标准化公式",
            "default": None,
            "help": "x 是填补后的数值。每列可用 mean、std、min、max、median，支持加减乘除和括号。",
        },
        "column_rules": {
            "kind": "kwargs",
            "label": "按列设置",
            "default": None,
            "help": "只修改选中列的填补方式或标准化方法，其他设置沿用默认值。",
        },
    },
    "cache": True,
}
