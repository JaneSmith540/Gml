"""未知对象留在内核中。预览不遍历属性，也不调用自定义字符串方法。"""

from .execute import Outputs


def preview(value):
    if isinstance(value, Outputs):
        stats = [
            {"label": name, "value": type(item).__name__}
            for name, item in vars(value).items()
        ]
        summary = f"{len(stats)} 个输出"
    else:
        stats = [{"label": "Python 类型", "value": type(value).__name__}]
        summary = type(value).__name__
        if type(value) in (str, int, float, bool) and (
            type(value) is not int or value.bit_length() < 4096
        ):
            summary = str(value)[:160] or "空字符串"
    return {"summary": summary, "stats": stats, "tables": []}
