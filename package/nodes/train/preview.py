"""仅向界面传递模型描述和训练规模。"""


def summary(result):
    task = "分类" if result.task == "classification" else "回归"
    return (
        f"{task} · {type(result.model).__name__} · {result.prepared.train.width} 个特征"
    )


def preview(result):
    table = result.prepared.train
    return {
        "summary": summary(result),
        "model": type(result.model).__name__,
        "task": result.task,
        "target": result.prepared.target,
        "rows": table.height,
        "columns": table.columns,
    }
