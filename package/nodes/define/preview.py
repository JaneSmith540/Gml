"""预览算法、适用任务和模型参数，不访问训练数据。"""

from package.shared.ml.registry import ALIASES, training_models
from package.shared.ml.tasks import TASKS, task_label
from package.shared.table_preview import display_value

from .definition import SPEC


def preview(value):
    algorithm = value.algorithm
    label = SPEC["params"]["algorithm"]["optionLabels"].get(algorithm)
    model = None
    if label:
        kinds = [
            task_label(k) for k, aliases in ALIASES.items() if algorithm in aliases
        ]
        tasks = "或".join(kinds) + "（训练时确定）"
        has_depth = algorithm in ("tree", "forest")
    else:
        model = training_models()[algorithm]
        label = model.label
        tasks = "、".join(TASKS[key].label for key in model.tasks)
        has_depth = "max_depth" in model.parameters

    stats = [
        {"label": "算法", "value": algorithm},
        {"label": "适用任务", "value": tasks},
    ]
    options = value.kwargs
    if has_depth:
        depth = options.pop("max_depth", value.max_depth)
        stats.append(
            {
                "label": "树的最大深度",
                "value": display_value(depth) if depth is not None else "不限",
            }
        )
    if model is None or model.task != "forecasting":
        stats.append({"label": "随机种子", "value": value.seed})
    else:
        if "period" in model.parameters:
            stats.append({"label": "周期长度", "value": options.pop("period", 7)})
        if level := options.pop("interval", None):
            stats.append({"label": "预测区间", "value": level})
    stats.extend(
        {"label": name, "value": display_value(item)} for name, item in options.items()
    )
    return {"summary": f"{label} · 未训练", "stats": stats}
