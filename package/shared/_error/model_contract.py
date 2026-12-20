"""检查拼图声明的模型能力名。"""

from .base import GmlError


def check_capabilities(names):
    for name in names:
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise GmlError(
                "INVALID_CAPABILITY",
                "请用公开的方法名声明模型能力，例如 predict 或 transform。",
                field="capabilities",
            )
