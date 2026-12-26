"""检查拼图接线，给运行时错误补充拼图位置。"""

from contextlib import contextmanager
from typing import NoReturn
import warnings

from .base import GmlError, NodeError


def require_target(target):
    if not isinstance(target, str):
        raise GmlError("INVALID_TARGET", "target 必须是已有拼图的 ID。", field="target")


def unknown_type(kind: str) -> NoReturn:
    raise GmlError(
        "UNKNOWN_NODE_TYPE",
        f"尚未注册类型「{kind}」。请检查拼图类型和版本。",
        field="type",
    )


@contextmanager
def importing_sklearn():
    try:
        yield
    except ModuleNotFoundError as exc:
        raise GmlError(
            "MISSING_SKLEARN",
            '缺少 sklearn 依赖。请运行 python -m pip install -e ".[sklearn]"',
        ) from exc


def require_multiple(port, refs, minimum):
    if not isinstance(refs, list) or len(refs) < minimum:
        raise GmlError(
            "TOO_FEW_INPUTS",
            f"请在「{port}」中用列表连接至少 {minimum} 张表。",
            port=port,
        )


def check_inputs(inputs, ports, optional=(), multiple=None):
    for port, ref in inputs.items():
        if port not in ports:
            raise GmlError(
                "UNKNOWN_INPUT",
                f"没有输入端口「{port}」。请核对输入端口名。",
                port=port,
            )
        if multiple and port in multiple:
            require_multiple(port, ref, multiple[port])
        elif isinstance(ref, list):
            raise GmlError(
                "SINGLE_TABLE_REQUIRED",
                f"输入「{port}」只接收一张表。请填写单个上游拼图 ID。",
                port=port,
            )
    for port in ports:
        if port not in inputs and port not in optional:
            raise GmlError(
                "MISSING_INPUT", f"缺少输入「{port}」。请连接上游拼图。", port=port
            )


def check_connection(ports, port, source, ref, *, advisory=False, warn=False):
    if ports.accepts(port, source):
        return
    expected = [item.to_dict() for item in ports.inputs[port]]
    names = {
        "Table": "数据表",
        "Prepared": "处理后的特征",
        "Report": "评估结果",
        "ModelDefinition": "模型定义",
        "ConfiguredModel": "已配置的模型",
    }
    labels = [
        names.get(item["format"], item["format"])
        if item["kind"] == "Data"
        else "提供 " + "、".join(item["capabilities"]) + " 的模型"
        for item in expected
    ]
    if ports.advisory or advisory:
        if (
            warn
            and getattr(source, "format", "") != "Any"
            and not any(item.get("format") == "Any" for item in expected)
        ):
            warnings.warn(
                f"「{ref}」的声明与「{port}」需要的{'或'.join(labels)}不一致，将继续运行。",
                UserWarning,
                stacklevel=2,
            )
        return
    raise GmlError(
        "INCOMPATIBLE_PORT",
        f"「{ref}」无法接到「{port}」。这里需要{'或'.join(labels)}，请检查上游出口。",
        port=port,
        details={"source": ref, "provided": source.to_dict(), "expected": expected},
    )


def check_output(ref, outputs, port):
    """只允许读取拼图定义中声明的出口。运行终点可以选择整块拼图。"""
    parent, dot, name = ref.partition(".")
    if not dot and (port is None or not outputs):
        return
    if dot and name in outputs:
        return
    if outputs:
        choices = "、".join(f"「{parent}.{key}」" for key in outputs)
        hint = f"请选择一个出口，可选 {choices}。"
    else:
        hint = f"这块拼图只有默认输出，请改填「{parent}」。"
    raise GmlError(
        "UNKNOWN_OUTPUT" if dot else "OUTPUT_REQUIRED",
        f"无法从「{ref}」确定要读取的数据。{hint}",
        port=port,
        field="target" if port is None else None,
    )


@contextmanager
def at_node(node_id: str):
    """只补充一次拼图 ID，详细的技术信息留在原始异常链中。"""
    try:
        yield
    except NodeError:
        raise
    except GmlError as exc:
        raise NodeError(
            exc.node_id or node_id,
            exc.message,
            code=exc.code,
            field=exc.field,
            port=exc.port,
            details=exc.details,
        ) from exc
    except IndexError as exc:
        raise NodeError(
            node_id,
            "读取数据时下标越界。请检查样本数、特征数和输入表的大小。",
            code="INDEX_OUT_OF_RANGE",
        ) from exc
    except (TypeError, ValueError) as exc:
        raise NodeError(
            node_id, "无法处理输入。请核对表格内容和拼图参数。", code="INVALID_INPUT"
        ) from exc
