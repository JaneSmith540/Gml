"""把同一行的图像和文本转换为数值特征。"""

TYPE = "table.ExtractFeatures@1"
SPEC = {
    "label": "提取特征",
    "description": "选择图片列、文本列或两者进行特征提取。将「处理后的特征」接到「训练模型」，或从「特征表」导出第一张表的数值特征。",
    "category": "数据处理",
    "inputs": {"data": "Frame", "other": "Frame"},
    "inputLabels": {"data": "学习规则的数据", "other": "按相同规则处理的数据"},
    "optionalInputs": ["other"],
    "output": "Prepared",
    "outputs": {"prepared": "Prepared", "train": "Frame", "rules": "Preprocessor"},
    "defaultOutput": "prepared",
    "outputLabels": {
        "prepared": "处理后的特征",
        "train": "特征表",
        "rules": "已学到的处理规则",
    },
    "outputLabel": "处理后的特征",
    "params": {
        "target": {
            "kind": "column",
            "label": "目标列",
            "default": "",
            "help": "训练时指定要预测的列。仅提取特征时可留空。特征表不含目标列。",
        },
        "image_column": {
            "kind": "column",
            "label": "图片列",
            "default": "",
            "optionLabels": {"": "不使用图片"},
            "help": "将 JPEG 或 PNG 图片转换为 16 × 16 的彩色像素。图片列和文本列至少选一列。",
        },
        "text_column": {
            "kind": "column",
            "label": "文本列",
            "default": "",
            "optionLabels": {"": "不使用文本"},
            "help": "只用第一张表学习字符 TF-IDF 词表，最多提取 512 个文本特征。",
        },
    },
    "cache": True,
}
