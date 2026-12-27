"""打开本地数据库之前，检查文件和所在目录。"""

import stat

from .base import GmlError


def _redirected(info):
    # Windows 的目录连接也会把访问重定向到别处。
    return stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def check_files(path, code, label):
    parent = path.parent.lstat()
    if _redirected(parent) or not stat.S_ISDIR(parent.st_mode):
        raise GmlError(code, f"请将{label}的存储目录恢复为普通目录。")
    # SQLite 会自动打开同名日志文件，也要阻止它们指向其他文件。
    for suffix in ("", "-journal", "-wal", "-shm"):
        file = path.with_name(path.name + suffix)
        try:
            info = file.lstat()
        except FileNotFoundError:
            continue
        if _redirected(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise GmlError(
                code,
                f"请检查 {file.name}，{label}文件必须是普通文件，不能使用链接。",
            )
