"""导出目录由运行方指定，工作流只保存文件名。"""

TYPE = "table.Export@1"
SPEC = {
    "label": "导出文件",
    "description": "将整张表保存为 CSV。接入提交模板后，先核对行数和列名，再按模板顺序导出。",
    "category": "数据处理",
    "inputs": {"data": "Frame", "template": "Frame"},
    "optionalInputs": ["template"],
    "inputLabels": {"data": "要导出的表", "template": "提交模板"},
    "output": "Frame",
    "outputLabel": "已导出的表",
    "params": {
        "filename": {
            "kind": "text",
            "label": "文件名",
            "default": "data.csv",
            "help": "例如 result.csv。只填文件名，省略扩展名时自动加上 .csv。",
        },
        "id_column": {
            "kind": "column",
            "label": "编号列（可选）",
            "default": "",
            "help": "检查编号是否唯一。接入模板后按编号排列，留空时保留原行序。",
        },
        "probability_columns": {
            "kind": "text",
            "label": "概率列（可选）",
            "default": "",
            "help": "检查指定列的值是否在 0 到 1 之间。多个列名用逗号分隔。",
        },
    },
    "cache": False,
}
