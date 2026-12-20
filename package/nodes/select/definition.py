"""用有序的列名对表达选列和改名。"""

TYPE = "table.SelectColumns@1"
SPEC = {
    "label": "选列与改名",
    "description": "按指定顺序保留列，可同时修改列名。原表保持不变。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "输入表",
    "output": "Frame",
    "outputLabel": "选好的列",
    "params": {
        "columns": {
            "kind": "kwargs",
            "default": {},
            "label": "保留哪些列",
            "help": '默认保留全部列。用 {"pairs": [["编号", "id"], ["分数", "分数"]]} 按顺序选列。要对所有折生效，请在划分数据前选列。',
        }
    },
    "cache": True,
}
