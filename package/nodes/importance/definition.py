"""直接读取模型权重，或在指定的验证表上重复置换原始列。"""

from package.shared.ml.metrics import METRICS, PERMUTATION_METRICS

TYPE = "table.FeatureImportance@1"
_METRICS = {
    "auto": "分类用准确率，回归用 RMSE",
    **{
        key: METRICS[key].label for keys in PERMUTATION_METRICS.values() for key in keys
    },
}
SPEC = {
    "label": "计算特征重要性",
    "description": "读取模型系数或不纯度下降占比。选择置换重要性时，请接入含真实目标值的原始验证表。",
    "category": "评估",
    "inputs": {"model": "Fitted", "data": "Frame"},
    "inputLabels": {"model": "训练好的模型", "data": "置换用的验证表"},
    "optionalInputs": ["data"],
    "output": "Frame",
    "outputLabel": "特征重要性表",
    "params": {
        "method": {
            "kind": "choice",
            "label": "计算方法",
            "default": "native",
            "options": ["native", "permutation"],
            "optionLabels": {"native": "模型内置", "permutation": "置换重要性"},
            "help": "模型内置方法读取线性系数或树的重要性。置换方法会逐列打乱验证数据，比较预测表现。",
        },
        "metric": {
            "kind": "choice",
            "label": "评价指标",
            "default": "auto",
            "options": list(_METRICS),
            "optionLabels": _METRICS,
        },
        "repeats": {
            "kind": "int",
            "label": "重复次数",
            "default": 5,
            "min": 1,
            "max": 30,
            "help": "每列打乱的次数。总预测次数为原始列数乘以重复次数，再加一次基准预测。",
        },
        "seed": {
            "kind": "int",
            "label": "随机种子",
            "default": 42,
            "min": 0,
            "max": 2**32 - 1,
        },
    },
    "cache": True,
}
