"""运行包只从受信任的安装目录读取指定文件。"""

from contextlib import contextmanager

from .base import GmlError


@contextmanager
def running():
    try:
        yield
    except GmlError as exc:
        raise SystemExit(str(exc)) from None
    except OSError as exc:
        raise SystemExit(
            "无法读取工作流文件。请检查运行包是否完整以及目录访问权限。"
        ) from exc


def source_file(root, relative):
    path = root / relative
    if path.resolve() != path or not path.is_file():
        raise GmlError(
            "BUNDLE_SOURCE_MISSING",
            f"运行包缺少源文件「{relative}」或它指向了链接。请检查 GML 安装目录。",
        )
    return path


@contextmanager
def packaging():
    try:
        yield
    except OSError as exc:
        raise GmlError(
            "BUNDLE_WRITE_FAILED",
            "无法生成运行包。请检查 GML 安装目录、临时目录权限和可用空间。",
        ) from exc


def ambiguous_file(name, references):
    raise GmlError(
        "AMBIGUOUS_INPUT",
        f"有多份文件的原名都是「{name}」。请在数据目录中分别使用完整文件名"
        f"「{'」、「'.join(sorted(references))}」。",
        field="file",
    )


@contextmanager
def output_directory():
    try:
        yield
    except OSError as exc:
        raise GmlError(
            "INVALID_OUTPUT", "无法创建输出目录。请用 --output-dir 指定可写目录。"
        ) from exc
