"""内核边界负责隔离进程错误和用户可读的拼图错误。"""

from contextlib import contextmanager

from .base import GmlError
from .workflow import as_object


def check_request(action, request):
    fields = {
        "run": {"graph", "target", "workspace"},
        "run-all": {"graph", "workspace"},
        "column-hints": {"graph", "workspace", "target"},
        "columns": {"graph", "workspace", "target"},
        "page": {"runId", "offset", "workspace", "target", "fold"},
        "object-preview": {"workspace", "kind", "id"},
        "importance": {
            "workspace",
            "runId",
            "target",
            "dataId",
            "metric",
            "repeats",
            "seed",
        },
        "column-stats": {
            "workspace",
            "runId",
            "target",
            "table",
            "fold",
            "columns",
            "metrics",
            "distribution",
        },
        "save": {"runId", "workspace", "target", "kind", "table", "fold"},
        "download": {
            "runId",
            "workspace",
            "target",
            "table",
            "fold",
            "columns",
            "metrics",
        },
        "profile-object": {
            "runId",
            "workspace",
            "target",
            "table",
            "fold",
            "columns",
            "metrics",
        },
        "objects": {"workspace"},
        "rename-object": {"workspace", "id", "name"},
        "reset": set(),
    }
    if action not in fields:
        raise GmlError(
            "UNKNOWN_ACTION", "请选择运行、查看或保存结果、读取列名或重启内核。"
        )
    as_object(request, "请求", fields[action])
    if request.get("workspace", "empty") not in ("local", "sklearn", "empty"):
        raise GmlError("UNKNOWN_WORKSPACE", "请重新选择工作流起点。", field="workspace")


def require_page(latest, run_id):
    if latest is None or latest["runId"] != run_id:
        raise GmlError("RESULT_EXPIRED", "这次运行的结果已释放，请重新运行选中的拼图。")


def require_result(values, target):
    if not isinstance(target, str) or target not in values:
        raise GmlError(
            "UNKNOWN_RESULT", "请从这次运行已生成的结果中选择。", field="target"
        )


def reply(operation, *args):
    """只把可显示的错误交给调用方，保留拼图和参数的位置。"""
    try:
        return {"result": operation(*args)}
    except GmlError as exc:
        return {"error": exc.to_dict()}
    except Exception:
        return {
            "error": GmlError(
                "RUN_FAILED", "无法完成计算，请检查拼图输入和本机运行环境。"
            ).to_dict()
        }


def unpack(message):
    if "error" not in message:
        return message["result"]
    error = message["error"]
    raise GmlError(
        error["code"],
        error["message"],
        node_id=error.get("nodeId"),
        field=error.get("field"),
        port=error.get("port"),
        details=error.get("details"),
    )


@contextmanager
def exclusive(lock, *, timeout=0):
    if not lock.acquire(timeout=timeout):
        raise GmlError("KERNEL_BUSY", "内核正在计算。请等运行结束后再操作。")
    try:
        yield
    finally:
        lock.release()


@contextmanager
def exchange(stop):
    try:
        yield
    except TimeoutError as exc:
        stop()
        raise GmlError(
            "KERNEL_TIMEOUT", "本次计算超时，内核已停止。请减少数据量或调整运行时限。"
        ) from exc
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        stop()
        raise GmlError("KERNEL_STOPPED", "内核连接已中断，请重新运行。") from exc


def check_response(connection, timeout):
    if not connection.poll(timeout):
        raise TimeoutError()


@contextmanager
def serving():
    try:
        yield
    except (EOFError, OSError):
        return
