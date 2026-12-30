"""文本匹配只比较同一行的两列。"""

TYPE = "table.TextSimilarity@1"
OUTPUT_COLUMNS = ("相似度", "是否匹配")
SPEC = {
    "label": "文本相似度",
    "description": "逐行比较两列文本，按字符重合程度计算相似度和文本匹配结果。适合核对近似名称，不判断同义词。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "输入表",
    "output": "Frame",
    "outputLabel": "匹配结果",
    "params": {
        "left_column": {
            "kind": "column",
            "label": "第一列文本",
            "default": "",
            "optionLabels": {"": "选择第一列文本"},
        },
        "right_column": {
            "kind": "column",
            "label": "第二列文本",
            "default": "",
            "optionLabels": {"": "选择第二列文本"},
        },
        "threshold": {
            "kind": "float",
            "label": "匹配阈值",
            "default": 0.8,
            "min": 0,
            "max": 1,
            "help": "相似度大于或等于阈值时标为匹配。取值为 0 到 1，调高阈值会更严格。",
        },
    },
    "cache": True,
}
