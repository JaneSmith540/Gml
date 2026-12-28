"""声明与「训练模型」共用的参数约束和默认值。"""

TYPE = "model.Configure@1"
SPEC = {
    "label": "配置模型",
    "description": "接入「选择模型」，设置训练时使用的模型参数。可为同一算法分别配置多组参数。",
    "category": "训练与预测",
    "inputs": {"definition": "ConfigurableModel"},
    "inputLabel": "模型定义",
    "output": "ModelDefinition",
    "outputLabel": "已配置的模型定义",
    "params": {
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
