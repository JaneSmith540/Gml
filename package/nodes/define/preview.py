"""预览算法和适用任务，不访问训练数据。"""

from package.shared.ml.registry import models_for
from package.shared.ml.tasks import TASKS

from .definition import SPEC


def preview(value, *, status="未训练"):
    algorithm = value.algorithm
    label = SPEC["params"]["algorithm"]["optionLabels"].get(algorithm)
    if label:
        tasks = "分类或回归（训练时确定）"
    else:
        model = models_for(("tabular",))[algorithm]
        label = model.label
        tasks = "、".join(TASKS[key].label for key in model.tasks)
    return {
        "summary": f"{label} · {status}",
        "stats": [
            {"label": "算法", "value": algorithm},
            {"label": "适用任务", "value": tasks},
        ],
    }
