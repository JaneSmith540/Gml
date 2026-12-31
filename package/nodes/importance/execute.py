"""将模型预览使用的权重或置换分数整理为可继续接线的表格。"""

from statistics import fmean

import polars as pl

from package.shared._error.importance import check_method
from package.shared._error.prediction import fitted_model
from package.shared.importance import model_importance, permutation
from package.shared.ml.metrics import METRICS


def feature_importance(
    model, data=None, *, method="native", metric="auto", repeats=5, seed=42
) -> pl.DataFrame:
    """按重要性降序排列。数值保留原单位，不按本次结果的总和重新归一化。"""
    fitted = fitted_model(model, port="model")
    info = model_importance(fitted)
    check_method(method, info)
    if method == "permutation":
        if metric == "auto":
            metric = info["permutationMetrics"][0]
        result = permutation(fitted, data, metric=metric, repeats=repeats, seed=seed)
        fields = {
            "特征名": result["columns"],
            "特征重要性": result["values"],
            "标准差": result["std"],
            "计算方法": "置换重要性",
            "特征来源": "原始列",
            "评价指标": METRICS[metric].label,
            "基准值": result["baseline"],
            "重复次数": repeats,
            "随机种子": seed,
        }
    else:
        fields = {"特征名": fitted.preprocessor.columns}
        if "importance" in info:
            fields["特征重要性"] = info["importance"]
            fields["计算方法"] = (
                "不纯度下降占比" if info["importanceIsShare"] else "树模型重要性"
            )
        else:
            rows = info["coefficients"]["values"]
            fields["特征重要性"] = [
                fmean(map(abs, column)) for column in zip(*rows, strict=True)
            ]
            fields["计算方法"] = "平均绝对系数" if len(rows) > 1 else "系数绝对值"
            if len(rows) == 1:
                fields["系数"] = rows[0]
        fields["特征来源"] = "模型输入特征"
    return pl.DataFrame(fields).sort("特征重要性", descending=True, maintain_order=True)
