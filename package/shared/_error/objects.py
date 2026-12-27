"""本机工作台的对象目录和内容只供当前服务读取。"""

from contextlib import contextmanager
import sqlite3

from .base import GmlError


@contextmanager
def storage():
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        raise GmlError(
            "OBJECT_STORE_FAILED",
            "无法读写对象栏，请检查工作台临时目录的权限和可用空间。",
        ) from exc
