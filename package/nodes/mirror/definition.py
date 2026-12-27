"""镜像只有输出，来源对象由工作流中的稳定标识指定。"""

MIRROR_KINDS = {"object.Data@1": "data", "object.Model@1": "model"}


def _spec(label, output, output_label):
    return {
        "label": label,
        "description": "读取对象栏中选定的" + output_label + "，无需重新运行来源拼图。",
        "category": "对象栏",
        "inputs": {},
        "output": output,
        "outputLabel": output_label,
        "params": {"object_id": {"kind": "text", "label": "对象 ID", "default": ""}},
    }


SPECS = {
    "object.Data@1": _spec("数据镜像", "Frame", "数据表"),
    "object.Model@1": _spec("模型镜像", "Fitted", "训练好的模型"),
}
