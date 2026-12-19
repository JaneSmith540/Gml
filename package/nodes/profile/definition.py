"""「查看列概览」把每一列的统计结果排成一行。"""

TYPE = "table.Profile@1"
SPEC = {
    "label": "查看列概览",
    "description": "统计每一列的空值和不同取值。数值列另列出最小值、平均值和最大值。NaN 按空值处理。",
    "category": "数据分析",
    "inputs": {"data": "Frame"},
    "inputLabel": "数据表",
    "output": "Frame",
    "outputLabel": "列概览",
    "params": {},
    "cache": True,
}
