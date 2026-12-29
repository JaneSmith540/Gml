"""工作流只保存文件名，数据目录由运行方提供。"""

TYPE = "dataset.File@1"
SPEC = {
    "label": "读取本地表格",
    "description": "读取本地表格或图片 ZIP。图片按文件名排序，每张图片占一行。",
    "category": "数据来源",
    "inputs": {},
    "output": "Frame",
    "outputLabel": "数据表",
    "nextHint": "预览前几行，核对列名、编号和缺失值。",
    "params": {
        "file": {
            "label": "数据文件",
            "kind": "file",
            "default": "",
            "help": "支持带表头的 UTF-8 CSV、TSV，以及 Parquet、JSONL 和图片 ZIP。分类时将图片按类别分文件夹，回归时将图片和 labels.csv 放在 ZIP 根目录。预测新图片时只需图片。",
        },
        "text_columns": {
            "label": "按文本读取的列",
            "kind": "text",
            "default": "",
            "help": "仅用于 CSV、TSV。用逗号分隔列名，保留 0007、NA 等编号。留空时自动判断类型。",
        },
    },
}
