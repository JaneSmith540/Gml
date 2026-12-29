"""根据本机 sklearn 的默认值和可识别的约束生成参数控件。"""

from functools import cache
from inspect import Parameter, signature
from numbers import Integral, Real

from package.shared._error.sklearn import json_default


def _numbers(rules):
    # sklearn 对样本数、特征数等参数同时接受整数个数和浮点比例。
    # 表单以整数填写折数，即使同一参数还接受单次留出的比例。
    if "cv_object" in rules:
        return {"number": "int", "min": 2}
    intervals = {}
    for rule in rules:
        kind = getattr(rule, "type", None)
        if (
            isinstance(kind, type)
            and issubclass(kind, Real)
            and hasattr(rule, "closed")
        ):
            intervals["int" if kind is Integral else "float"] = rule
    if not intervals:
        if Integral in rules or Real in rules:
            return {"number": "int" if Integral in rules else "float"}
        return {}

    kind = "both" if len(intervals) == 2 else next(iter(intervals))
    interval = intervals.get("int") or intervals["float"]
    field = {"number": kind}
    for side, key in (("left", "min"), ("right", "max")):
        bound = getattr(interval, side, None)
        if bound is not None:
            field[key] = bound
            if interval.closed not in {side, "both"}:
                field[key + "Open"] = True
    return field


def _field(name, value, rules):
    field = json_default(value)
    if not field or field["default"] in ("warn", "deprecated"):
        return None
    # 某些约束允许留空，但计算近邻和迭代时仍要求数字。l1_ratio 的空值已弃用。
    nullable = None in rules or "cv_object" in rules
    if value is not None and name in {
        "n_neighbors",
        "radius",
        "p",
        "max_iter",
        "l1_ratio",
    }:
        nullable = False
    choices = [None] if nullable else []
    if "boolean" in rules or ("verbose" in rules and isinstance(value, bool)):
        choices.extend([False, True])
    for rule in rules:
        if getattr(rule, "type", None) is str:
            options = set(getattr(rule, "options", ())) - set(
                getattr(rule, "deprecated", ())
            )
            # 组合模型从头训练，基础模型均能给出概率，但树模型没有决策函数。
            if name == "cv":
                options.discard("prefit")
            if name in {"response_method", "stack_method", "chain_method"}:
                options -= {"decision_function", "predict_log_proba"}
            # 默认特征可能为负。预计算的矩阵、回调和特殊距离需要额外输入。
            if name == "kernel":
                options -= {"precomputed", "chi2", "additive_chi2", "polynomial"}
            if name == "metric":
                options &= {
                    "euclidean",
                    "manhattan",
                    "chebyshev",
                    "minkowski",
                    "cosine",
                }
            choices.extend(sorted(options))

    field.update(_numbers(rules))
    if name in {"epsilon", "power_t"}:
        field.setdefault("min", 0)
    if name == "thresholds":
        # 调优时至少需要比较两个候选阈值。
        field["min"] = 2
    if name == "n_subsamples":
        field["min"] = 1
    if isinstance(value, tuple) and "number" in field:
        field["list"] = True
    if field.get("number") == "both" and isinstance(value, float) and value == 1.0:
        # JSON 在浏览器中无法区分 1 个特征和 100% 的特征。
        field["defaultFraction"] = True
    if choices:
        field["choices"] = choices
    if not field.get("number") and (len(choices) < 2 or value not in choices):
        return None
    return field


@cache
def parameter_fields(cls):
    """约束是 sklearn 的内部接口。无法识别的参数保留在「额外模型参数」中。"""
    constraints = getattr(cls, "_parameter_constraints", {})
    fields = {}
    # 读取构造签名，避免为只接收外部估计器的类创建无效实例。
    for name, param in signature(cls).parameters.items():
        value = param.default
        if value is Parameter.empty:
            continue
        # 阈值调优使用多折验证时，必须用全部训练行重新拟合。
        if name == "refit" and cls.__name__ == "TunedThresholdClassifierCV":
            continue
        if name in {"random_state", "max_depth", "n_jobs", "n_targets", "scoring"}:
            continue
        rules = constraints.get(name)
        if not isinstance(rules, (list, tuple)):
            continue
        field = _field(name, value, rules)
        if field:
            fields[name] = field
    return fields
