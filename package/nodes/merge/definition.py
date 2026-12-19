"""一个可增加连线的入口，保留用户指定的表格顺序。"""

TYPE = "table.Merge@1"
SPEC = {
    "label": "合并列",
    "description": "将两张或更多表横向拼接。第一张表决定行的顺序，列数可以不同。",
    "category": "数据处理",
    "inputs": {"tables": "Frame"},
    "multipleInputs": {"tables": 2},
    "inputLabel": "要合并的数据表",
    "output": "Frame",
    "outputLabel": "合并后的表",
    "params": {
        "align": {
            "label": "行对齐方式",
            "kind": "choice",
            "default": "auto",
            "options": ["auto", "inner", "position"],
            "optionLabels": {
                "auto": "自动对齐",
                "inner": "按原行号取交集",
                "position": "按行位置合并",
            },
            "help": "默认按原行号匹配。没有原行号时从 1 开始编号。取交集只保留所有表共有的行。",
        }
    },
    "cache": True,
}
