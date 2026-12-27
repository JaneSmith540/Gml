"""本机工作台的对象目录和内容只供当前服务读取。"""

from contextlib import contextmanager
import json
import sqlite3

from .base import GmlError


def check_key(key):
    if key is not None and (not isinstance(key, bytes) or not key):
        raise GmlError(
            "INVALID_OBJECT_KEY",
            "无法打开对象栏，请检查项目的签名密钥。",
        )


def invalid_signature():
    raise GmlError(
        "OBJECT_INTEGRITY_FAILED",
        "无法验证此版本的来源或完整性。请重新运行原拼图，生成新版本。",
    )


def incompatible_version():
    raise GmlError(
        "OBJECT_VERSION_MISMATCH",
        "此版本的保存格式或运行环境与当前环境不兼容。"
        "请切换到保存时的环境，或重新运行原拼图，生成新版本。",
    )


def catalog_info(raw):
    # 单条记录的说明损坏时，仍可浏览目录。实际读取对象前会验证签名。
    try:
        info = json.loads(raw)
        if isinstance(info, dict) and {"source", "output"} <= info.keys():
            return info
    except (ValueError, TypeError, RecursionError):
        pass
    return {"source": "", "output": "对象说明已损坏"}


@contextmanager
def storage():
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        raise GmlError(
            "OBJECT_STORE_FAILED",
            "无法读写对象栏，请检查工作台存储目录的权限和可用空间。",
        ) from exc
