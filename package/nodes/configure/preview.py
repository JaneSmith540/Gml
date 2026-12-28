"""展示这份配置的实际参数，避免将未训练的配置当作模型。"""

from package.shared.ml.registry import models_for
from package.shared.table_preview import display_value

from ..define.preview import preview as definition_preview


def preview(value):
    info = definition_preview(value, status="已配置，未训练")
    options = value.kwargs
    stats = info["stats"]
    stats.append({"label": "随机种子", "value": value.seed})
    algorithm = value.algorithm
    if algorithm != "linear" and (
        algorithm in ("tree", "forest")
        or "max_depth" in models_for(("tabular",))[algorithm].parameters
    ):
        depth = options.get("max_depth", value.max_depth)
        stats.append(
            {
                "label": "树的最大深度",
                "value": display_value(depth) if depth is not None else "不限",
            }
        )
    stats.extend(
        {"label": name, "value": display_value(item)}
        for name, item in options.items()
        if name != "max_depth"
    )
    return info
