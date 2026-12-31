"""在重复预测前检查置换重要性的模型、验证表和计算量。"""

import polars as pl

from ..ml.metrics import PERMUTATION_METRICS
from .base import GmlError
from .parameters import check_integer
from .prepare import check_frame
from .train import labeled_rows


def check_method(method, info):
    methods = info["importanceMethods"]
    if method == "native":
        if "coefficient" in methods or "impurity" in methods:
            return
        hint = (
            "当前模型没有可直接读取的重要性。请选择「置换重要性」并接入带目标列的验证表。"
            if "permutation" in methods
            else "当前模型没有可直接读取的重要性。请更换模型。"
        )
    elif method == "permutation":
        if "permutation" in methods:
            return
        hint = "置换重要性需要单目标表格分类或回归模型。"
    else:
        hint = "请选择模型原生重要性或置换重要性。"
    raise GmlError("INVALID_IMPORTANCE_METHOD", hint, field="method")


def check_options(task, columns, metric, repeats, seed):
    if not columns:
        raise GmlError(
            "UNSUPPORTED_IMPORTANCE",
            "置换重要性需要单目标表格分类或回归模型。",
            port="model",
        )
    if metric not in PERMUTATION_METRICS[task]:
        raise GmlError(
            "INVALID_IMPORTANCE_METRIC",
            "请选择与当前预测任务匹配的评价指标。",
            field="metric",
        )
    check_integer("repeats", repeats, "重复次数", 1, 30)
    check_integer("seed", seed, "随机种子", 0, 2**32 - 1)


def check_validation(data, fitted, columns, metric, repeats):
    if not isinstance(data, pl.DataFrame) or data.height < 2:
        raise GmlError(
            "MISSING_VALIDATION",
            "请接入至少两行、含有真实目标值的原始验证表。",
            port="data",
        )
    rules = fitted.preprocessor
    target = rules.target
    if target not in data:
        raise GmlError(
            "MISSING_TARGET",
            f"验证表缺少目标列「{target}」。请提供含有真实目标值的原始验证表。",
            port="data",
        )
    # 每次置换整列后都要重新转换。独热编码可能让中间结果宽于输入表。
    rounds = len(columns) * repeats
    width = max(len(step.columns) for step in rules.steps)
    if rounds > 2_000 or data.height * width * (rounds + 1) > 200_000_000:
        raise GmlError(
            "IMPORTANCE_TOO_LARGE",
            "置换计算量过大。请减少重复次数、验证行数或参与训练的特征数。",
            field="repeats",
        )
    check_frame(data, rules.steps[0].inputs, "data")
    y = data[target]
    if (
        y.dtype.is_nested()
        or y.dtype in (pl.Binary, pl.Object)
        or y.null_count()
        or (y.dtype.is_float() and not y.is_finite().all())
        or (fitted.task == "regression" and not y.dtype.is_numeric())
    ):
        raise GmlError(
            "INVALID_IMPORTANCE_TARGET",
            f"请检查验证表的「{target}」列。目标值不能缺失或无穷，回归任务需要数值列。",
            port="data",
        )
    labeled = labeled_rows(type(fitted.model).__name__, y)
    if labeled is not None and not labeled.all():
        raise GmlError(
            "UNLABELED_VALIDATION",
            f"请先从验证表移除「{target}」列中用 -1 标记的未标注行。",
            port="data",
        )
    if metric == "r2" and y.cast(pl.Float64).n_unique() < 2:
        raise GmlError(
            "UNDEFINED_R2",
            "验证表的目标值全都相同，无法计算 R²。请选择 MAE 或 RMSE。",
            field="metric",
        )
