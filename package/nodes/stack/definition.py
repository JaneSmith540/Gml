"""「按行追加」的两个表格入口及缺列处理选项。"""

TYPE = "table.Stack@1"
SPEC = {
    "label": "按行追加",
    "description": "按列名对齐，把第二张表的记录追加到第一张表末尾。保留重复行。",
    "category": "数据处理",
    "inputs": {"left": "Frame", "right": "Frame"},
    "inputLabels": {"left": "第一张表", "right": "第二张表"},
    "output": "Frame",
    "outputLabel": "追加后的表",
    "params": {
        "allow_missing": {
            "kind": "bool",
            "default": False,
            "label": "保留不同的列",
            "help": "开启后保留两张表的所有列，缺少的值留空。第二张表独有的列排在最后。",
        },
    },
    "cache": True,
}
