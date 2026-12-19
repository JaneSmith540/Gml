"""「取前几行」的输入、输出和参数。"""

TYPE = "table.FirstRows@1"
SPEC = {
    "label": "取前几行",
    "description": "按原顺序取表格开头的几行。行数不足时保留全部数据。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "原始表格",
    "output": "Frame",
    "outputLabel": "截取后的表格",
    "params": {
        "count": {"label": "保留行数", "kind": "int", "default": 10, "min": 1},
    },
    "cache": True,
}
