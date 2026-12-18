"""读取工作流 JSON，检查连线并按依赖排序。检查过程不会加载或执行拼图。"""

import json
import math
import re
from graphlib import CycleError, TopologicalSorter

MAX_GRAPH_BYTES = 256 * 1024


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"JSON 中字段 {key} 重复，请只保留一个")
        result[key] = value
    return result


def _finite_float(text: str) -> float:
    # 标准库默认接受 NaN、Infinity，过大的指数也可能被读成无穷大。
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"无法读取 {text}，请填写有限数字")
    return value


def decode(raw: str | bytes):
    """读取 JSON，拒绝同一对象内的重复字段和非有限数字。"""
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_keys,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"JSON 格式有误，请检查第 {exc.lineno} 行第 {exc.colno} 列"
        ) from exc
    except UnicodeError as exc:
        raise ValueError("请使用 UTF-8 编码的 JSON") from exc
    except RecursionError:
        raise ValueError("JSON 嵌套层数过多，请减少对象或数组的嵌套层数") from None


def check_graph_size(graph) -> None:
    """按解码后工作流的紧凑 UTF-8 表示计量，不计缩进和外层请求的转义。"""

    def size(value):
        return len(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        )

    try:
        if size(graph) <= MAX_GRAPH_BYTES:
            return
    except RecursionError:
        raise ValueError("工作流嵌套层数过多，请减少对象或数组的嵌套层数") from None
    except UnicodeError:
        raise ValueError("工作流含有无法编码为 UTF-8 的字符，请检查文本") from None
    nodes = graph.get("nodes") if isinstance(graph, dict) else None
    hint = ""
    if isinstance(nodes, dict) and nodes:
        largest = max(nodes, key=lambda k: size(nodes[k]))
        hint = f"占用最多的是拼图「{str(largest)[:80]}」。"
    raise ValueError(
        f"工作流超过 {MAX_GRAPH_BYTES // 1024} KiB。{hint}请减少所选列或拼图数量。"
    )


def ref_id(ref: str) -> str:
    """引用写成拼图 ID 或 ID.输出名。ID 本身不含点号。"""
    return ref.partition(".")[0]


def check_fields(value, path, allowed):
    extra = value.keys() - allowed
    if extra:
        raise ValueError(f"{path} 有未知字段 {sorted(extra)}")


def as_object(value, path, allowed=None):
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"{path} 必须是对象")
    if allowed is not None:
        check_fields(value, path, allowed)
    return value


def as_number(value, path, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{path} 需要 {low} 到 {high} 之间的有限数字")
    return float(value)


def _upstream(ref, path, nodes):
    if not isinstance(ref, str):
        raise ValueError(f"{path} 需要连接到已有拼图")
    parent, dot, output = ref.partition(".")
    if parent not in nodes:
        raise ValueError(f"{path} 引用的拼图「{parent}」不存在")
    if dot and (not output.isidentifier() or output.startswith("_")):
        raise ValueError(f"{path} 需要拼图 ID 或 ID.输出名，收到 {ref!r}")
    return parent


def _dependencies(key, node, nodes):
    if key in {"__proto__", "constructor", "prototype"}:
        raise ValueError(f"拼图 ID {key!r} 是保留名称，请换一个 ID")
    if not re.fullmatch(r"[\w-]{1,64}", key):
        raise ValueError(
            f"请将拼图 ID {key!r} 改为 1 到 64 个字母、汉字、数字、下划线或短横线"
        )
    as_object(node, key, {"type", "inputs", "params", "name", "inputCount"})
    if "name" in node:
        name = node["name"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 40
            or not name.isprintable()
        ):
            raise ValueError(f"{key}.name 需要 1 到 40 个可显示字符，不能全是空格")
    if not isinstance(node.get("type"), str) or not node["type"].strip():
        raise ValueError(f"{key}.type 需要填写拼图类型")
    if "inputCount" in node:
        count = node["inputCount"]
        if type(count) is not int or count < 0:
            raise ValueError(f"{key}.inputCount 需要非负整数")
    inputs = as_object(node.get("inputs", {}), f"{key}.inputs")
    parents = []
    for port, value in inputs.items():
        path = f"{key}.{port}"
        if isinstance(value, list):
            for index, ref in enumerate(value):
                parents.append(_upstream(ref, f"{path}[{index}]", nodes))
        else:
            parents.append(_upstream(value, path, nodes))
    as_object(node.get("params", {}), f"{key}.params")
    # 同一拼图的多个输出只算一个上游。按输入顺序去重，避免平行分支顺序漂移。
    return tuple(dict.fromkeys(parents))


def validate_graph(graph, *, draft=False, target=None) -> list[str]:
    """检查整张图，按依赖顺序返回拼图 ID。具体类型、端口和参数由执行引擎检查。"""
    as_object(graph, "工作流", {"schemaVersion", "nodes", "layout"})
    if type(graph.get("schemaVersion")) is not int or graph["schemaVersion"] != 1:
        raise ValueError("工作流需要整数 schemaVersion=1")
    nodes = as_object(graph.get("nodes"), "nodes")
    if len(nodes) > 256:
        raise ValueError("nodes 最多包含 256 块拼图")
    if not nodes and not draft:
        raise ValueError("工作流为空，请添加拼图后再运行")
    if target is not None and (not isinstance(target, str) or target not in nodes):
        raise ValueError("target 必须是已有拼图的 ID")
    dependencies = {key: _dependencies(key, node, nodes) for key, node in nodes.items()}
    layout = as_object(graph.get("layout", {}), "layout", nodes.keys())
    for key, point in layout.items():
        as_object(point, f"layout.{key}", {"x", "y"})
        for axis in ("x", "y"):
            as_number(point.get(axis), f"layout.{key}.{axis}", -1_000_000, 1_000_000)
    try:
        return list(TopologicalSorter(dependencies).static_order())
    except CycleError as exc:
        raise ValueError("拼图连线形成循环，请检查 " + " → ".join(exc.args[1])) from exc
