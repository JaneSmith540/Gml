"""检查项目的私有目录、文件和独占锁。"""

from contextlib import contextmanager
import os
import re
import stat

from .base import GmlError


def require_project(project):
    if project is None:
        raise GmlError(
            "NO_PROJECT", "请用 --project-dir 指定项目文件夹后再启动工作台。"
        )


def check_path(path, *, folder=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    valid = (
        stat.S_ISDIR(info.st_mode)
        if folder
        else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    )
    if not valid or path.resolve() != path:
        raise GmlError(
            "INVALID_PROJECT_PATH",
            f"请检查「{path.name}」，项目存储不能使用链接或特殊文件。",
        )


def check_marker(new, root):
    if new and any(
        (root / item).exists() for item in ("objects", "drafts.sqlite", "uploads")
    ):
        raise GmlError("INVALID_PROJECT", "项目标识缺失，请从备份恢复 project.id。")


def check_identity(identity):
    if not re.fullmatch(rb"[0-9a-f]{32}", identity):
        raise GmlError("INVALID_PROJECT", "项目标识已损坏，请从备份恢复 .gml 目录。")


def check_secret(secret):
    if len(secret) != 32:
        raise GmlError(
            "INVALID_PROJECT_KEY", "无法读取当前用户的对象密钥，请从备份恢复密钥文件。"
        )


def lock(file):
    # 进程退出或文件关闭时由操作系统释放。项目标识不随锁的释放而删除。
    try:
        if os.name == "nt":
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise GmlError(
            "PROJECT_BUSY", "无法锁定项目。请先关闭已打开这个项目的工作台服务。"
        ) from exc


@contextmanager
def opening():
    try:
        yield
    except (OSError, RuntimeError) as exc:
        raise GmlError(
            "PROJECT_OPEN_FAILED",
            "无法打开项目，请检查项目和用户目录的权限与可用空间。",
        ) from exc
