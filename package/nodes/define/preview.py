"""预览算法、适用任务和模型参数，不访问训练数据。"""

from package.shared.ml.registry import models_for
from package.shared.ml.tasks import TASKS
from package.shared.table_preview import display_value

from .definition import SPEC


def preview(value):
    algorithm = value.algorithm
    label = SPEC["params"]["algorithm"]["optionLabels"].get(algorithm)
    if label:
        tasks = "分类或回归（训练时确定）"
        has_depth = algorithm in ("tree", "forest")
    else:
        model = models_for(("tabular",))[algorithm]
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
    stats.append({"label": "随机种子", "value": value.seed})
    stats.extend(
        {"label": name, "value": display_value(item)} for name, item in options.items()
    )
    return {"summary": f"{label} · 未训练", "stats": stats}
