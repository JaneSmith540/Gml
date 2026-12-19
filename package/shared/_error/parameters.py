"""直接调用拼图和运行工作流时共用的参数检查。"""

from .base import GmlError


def check_integer(name, value, label, minimum, maximum=None):
    if (
        type(value) is int
        and value >= minimum
        and (maximum is None or value <= maximum)
    ):
        return
    if maximum is not None:
        expected = f"{minimum} 到 {maximum} 之间的整数"
    elif minimum == 1:
        expected = "正整数"
    else:
        expected = f"不小于 {minimum} 的整数"
    raise GmlError("INVALID_INTEGER", f"请在「{label}」中填写{expected}。", field=name)


def check_parameters(params, fields):
    for name, value in params.items():
        if name not in fields:
            raise GmlError(
                "UNKNOWN_PARAMETER",
                f"没有参数「{name}」。请核对拼图的参数名。",
                field=name,
            )
        field = fields[name]
        if field["kind"] == "int":
            check_integer(name, value, field["label"], field["min"], field.get("max"))
