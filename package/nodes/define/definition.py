"""算法选项与「训练模型」一致，预测任务在训练时确定。"""

TYPE = "model.Define@1"
SPEC = {
    "label": "选择模型",
    "description": "选择算法来定义模型。可直接接到「训练模型」，也可先接到「配置模型」。",
    "category": "训练与预测",
    "inputs": {},
    "output": "ConfigurableModel",
    "outputLabel": "模型定义",
    "params": {
        "algorithm": {
            "kind": "choice",
            "label": "算法",
            "default": "linear",
            "options": ["linear", "tree", "forest"],
            "optionLabels": {
                "linear": "线性模型",
                "tree": "决策树",
                "forest": "随机森林",
            },
            "help": "线性模型在分类任务中使用逻辑回归，在回归任务中使用线性回归。",
        },
    },
    "cache": True,
}


def algorithm_field():
    """按需生成画布目录，保留按任务自动选型的三个原有选项。"""
    from package.shared.ml.registry import (
        ALIASES,
        LINEAR_ITERATIONS,
        models_for,
        search_catalog,
    )

    params = SPEC["params"]
    field = params["algorithm"]
    labels = field["optionLabels"].copy()
    models = {}
    for name, model in models_for(("tabular",)).items():
        labels[name] = model.label
        models[name] = {
            "task": model.task,
            "tasks": list(model.tasks),
            "modalities": list(model.modalities),
            "provider": model.provider,
            "learningMode": model.learning_mode,
            "group": model.group,
            "aliases": list(model.aliases),
            "parameters": sorted(model.parameters),
            "maxDepth": "max_depth" in model.parameters,
            "fields": model.execution.fields(model),
        }
    return {
        **field,
        "options": [*field["options"], *models],
        "optionLabels": labels,
        "estimators": models,
        "searchCatalog": search_catalog(),
        "shortcuts": ALIASES,
        "linearIterations": LINEAR_ITERATIONS,
        "help": "「常用」中的算法随预测任务切换模型。支持概率预测的分类器会输出概率列。",
    }
