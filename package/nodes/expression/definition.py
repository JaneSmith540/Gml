"""表达式的表格输入、结果表和示例。"""

TYPE = "table.Expression@1"
SPEC = {
    "label": "自定义特征",
    "description": "用一行表达式增加或更新列，也可以把某列汇总为一行结果。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "输入表 df",
    "output": "Frame",
    "outputLabel": "结果表",
    "params": {
        "expression": {
            "kind": "text",
            "label": "表达式",
            "default": "df",
            "help": '例如 df["新列"] = df["原列"] + 5 或 df["target"].sum()。只支持部分 Python 写法。',
        },
    },
    "cache": True,
}
