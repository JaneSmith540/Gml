"""将本机服务的请求、目录和端口错误转成可供画布显示的提示。"""

from contextlib import contextmanager
import errno
from pathlib import Path
from secrets import compare_digest

from .base import GmlError


def directory(path, label):
    if path is None:
        return None
    folder = Path(path).resolve()
    if not folder.is_dir():
        raise GmlError("INVALID_DIRECTORY", f"找不到{label}，请指定已有的文件夹。")
    return folder


def check_static(index):
    if not index.is_file() or index.is_symlink():
        raise GmlError(
            "MISSING_CANVAS",
            "找不到画布。请在项目根目录运行 npm --prefix package/frontend run build。",
        )


def check_access(headers, address, token=None):
    if headers.get_all("Host") != [address]:
        raise GmlError("FORBIDDEN", "请使用本机服务打印的地址打开画布。")
    if token is not None:
        supplied = headers.get("X-GML-Token", "")
        if (
            headers.get_all("Origin") != ["http://" + address]
            or not supplied.isascii()
            or not compare_digest(supplied, token)
        ):
            raise GmlError("FORBIDDEN", "页面与本机服务不匹配，请刷新画布。")


def body_length(headers, content_type, maximum):
    lengths = headers.get_all("Content-Length", [])
    if (
        headers.get_content_type() != content_type
        or "Transfer-Encoding" in headers
        or len(lengths) != 1
        or not lengths[0].isascii()
        or not lengths[0].isdigit()
    ):
        raise GmlError("INVALID_REQUEST", "请用画布重新发送完整的请求。")
    if len(lengths[0]) > 10 or int(lengths[0]) > maximum:
        raise GmlError(
            "BODY_TOO_LARGE",
            f"请求超过 {maximum // (1024 * 1024)} MB。大表请通过 --data-dir 指定目录。",
        )
    return int(lengths[0])


def check_upload(enabled, size):
    if not enabled:
        raise GmlError("UPLOAD_DISABLED", "已指定数据目录，请填写其中的文件名。")
    if not size:
        raise GmlError("EMPTY_FILE", "请选择包含数据的表格。")


def check_chunk(chunk):
    if not chunk:
        raise GmlError("FILE_INCOMPLETE", "文件传输中断，请重新选择文件。")


@contextmanager
def responding(send):
    try:
        yield
    except GmlError as exc:
        status = {
            "FORBIDDEN": 403,
            "BODY_TOO_LARGE": 413,
            "KERNEL_BUSY": 409,
            "KERNEL_TIMEOUT": 504,
        }
        send(status.get(exc.code, 400), {"error": exc.to_dict()})
    except (BrokenPipeError, ConnectionResetError):
        return
    except OSError:
        send(
            500,
            {
                "error": {
                    "code": "IO_FAILED",
                    "message": "请检查本机临时目录的权限和可用空间。",
                }
            },
        )


@contextmanager
def allow_port_fallback(enabled):
    """只有默认端口被占用时才允许调用方重试。"""
    try:
        yield
    except OSError as exc:
        if not enabled or exc.errno != errno.EADDRINUSE:
            raise


@contextmanager
def launching(parser):
    try:
        yield
    except KeyboardInterrupt:
        return
    except GmlError as exc:
        parser.error(exc.message)
    except (OSError, OverflowError) as exc:
        parser.error(f"本机服务无法启动，请检查端口和目录权限。{exc}")
