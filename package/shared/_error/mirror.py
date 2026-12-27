"""对象镜像只接受标识，不能把用户输入当作工件路径。"""

import re

from .base import GmlError


def check_id(object_id):
    if not isinstance(object_id, str) or not re.fullmatch(r"[0-9a-f]{32}", object_id):
        raise GmlError(
            "INVALID_OBJECT_ID",
            "对象 ID 无效，请从对象栏重新选择数据或模型。",
            field="object_id",
        )


def unavailable(object_id):
    raise GmlError(
        "OBJECT_UNAVAILABLE",
        f"当前环境无法读取对象「{object_id}」。请在原工作台运行，或从对象栏选择可用对象。",
        field="object_id",
    )


def reject_bundle(references):
    if references:
        names = "、".join(f"「{key}」" for key in references)
        raise GmlError(
            "BUNDLE_OBJECT_REFERENCES",
            f"运行包无法携带镜像 {names} 引用的对象。请将镜像替换为可独立运行的拼图后再导出。",
            details={"references": references},
        )
