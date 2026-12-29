"""算法选项与「训练模型」一致，预测任务在训练时确定。"""

TYPE = "model.Define@1"
SPEC = {
    "label": "定义模型",
    "description": "选择模型算法并设置参数。将模型定义接到「训练模型」，可供多次训练使用。",
    "category": "训练与预测",
    "inputs": {},
    "output": "ModelDefinition",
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
            "help": "线性模型根据任务使用逻辑回归、线性回归或分位数回归。",
        },
        "max_depth": {"kind": "int", "label": "树的最大深度", "default": 6, "min": 1},
        "seed": {
            "kind": "int",
            "label": "随机种子",
            "default": 42,
            "min": 0,
            "max": 2**32 - 1,
        },
        "kwargs": {
            "kind": "kwargs",
            "label": "额外模型参数",
            "default": None,
            "help": "使用模型库的参数名。同名参数以此处的值为准。",
        },
    },
    "cache": True,
}


def algorithm_field(*, include_tabular=True):
    """按需生成画布目录，保留按任务自动选型的三个原有选项。"""
    from package.shared.ml.registry import (
        ALIASES,
        LINEAR_ITERATIONS,
        training_models,
        search_catalog,
    )

    params = SPEC["params"]
    field = params["algorithm"]
    labels = field["optionLabels"].copy()
    models = {}
    for name, model in training_models(include_tabular=include_tabular).items():
        labels[name] = model.label
        models[name] = {
            "task": model.task,
            "tasks": list(model.tasks),
            "modalities": list(model.modalities),
            "provider": model.provider,
            "learningMode": model.learning_mode,
            "group": model.group,
            "requirement": model.requirement,
            "aliases": list(model.aliases),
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
