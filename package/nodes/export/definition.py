"""导出目录由运行方指定，工作流只保存文件名。"""

TYPE = "table.Export@1"
SPEC = {
    "label": "导出文件",
    "description": "将所有行和列写入 UTF-8 CSV 文件。已有的同名文件会保留。",
    "category": "数据处理",
    "inputs": {"data": "Frame"},
    "inputLabel": "要导出的表",
    "output": "Frame",
    "outputLabel": "已导出的表",
    "params": {
        "filename": {
            "kind": "text",
            "label": "文件名",
            "default": "data.csv",
            "help": "例如 result.csv。只填文件名，省略扩展名时自动加上 .csv。",
        },
    },
    "cache": False,
}
