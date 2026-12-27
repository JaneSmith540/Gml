"""读取工作流 JSON，检查连线并按依赖排序。检查过程不会加载或执行拼图。"""

import json
from graphlib import TopologicalSorter

from package.shared._error import definitions
from package.shared._error import json as json_errors
from package.shared._error import workflow as errors
from package.shared._error.workflow import as_number, as_object, check_fields

__all__ = [
    "MAX_GRAPH_BYTES",
    "as_number",
    "as_object",
    "check_fields",
    "check_graph_size",
    "decode",
    "group_output_public",
    "ref_id",
    "validate_graph",
]

MAX_GRAPH_BYTES = 256 * 1024


def decode(raw: str | bytes):
    """读取 JSON，拒绝同一对象内的重复字段和非有限数字。"""
    with json_errors.reading():
        return json.loads(
            raw,
            object_pairs_hook=json_errors.unique_keys,
            parse_float=json_errors.finite_float,
            parse_constant=json_errors.finite_float,
        )


def check_graph_size(graph) -> None:
    """按解码后工作流的紧凑 UTF-8 表示计量，不计缩进和外层请求的转义。"""

    def size(value):
        return len(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        )

    with json_errors.encoding():
        total = size(graph)
        if total <= MAX_GRAPH_BYTES:
            return
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        largest = None
        if isinstance(nodes, dict) and nodes:
            largest = str(max(nodes, key=lambda k: size(nodes[k])))[:80]
    json_errors.too_large(total, MAX_GRAPH_BYTES, largest)


def ref_id(ref: str) -> str:
    """引用写成拼图 ID 或 ID.输出名。ID 本身不含点号。"""
    return ref.partition(".")[0]


def _output_targets(ref, nodes):
    # 与画布相同，训练拼图的默认出口是模型，接到「预测验证集」时读取预测表。
    owner = ref_id(ref)
    training = nodes[owner]["type"] == "table.Fit@1"
    for key, node in nodes.items():
        for port, value in node.get("inputs", {}).items():
            for item in value if isinstance(value, list) else [value]:
                if ref_id(item) != owner:
                    continue
                name = item.partition(".")[2] or ("fitted" if training else "output")
                if (
                    training
                    and name == "fitted"
                    and node["type"] == "table.Predict@1"
                    and port == "data"
                ):
                    name = "predictions"
                if ref == f"{owner}.{name}":
                    yield key


def group_output_public(key, ref, groups, nodes, descendants=None):
    """检查出口在本层及其内部各层是否公开。传入的组合层级必须已通过校验。"""
    if descendants is None:
        descendants = errors.check_groups(groups, nodes)
    owner = ref_id(ref)
    if owner not in nodes or owner not in descendants[key]:
        return False
    targets = set(_output_targets(ref, nodes))
    for layer in descendants[key] & groups.keys():
        if owner not in descendants[layer]:
            continue
        group = groups[layer]
        outputs = group.get("interface", {}).get("outputs", {})
        # 空闲出口、跨层接线和明确选出的模型都对外可见。上层不能绕过内层隐藏设置。
        if ref in outputs:
            if outputs[ref] is None:
                return False
        elif (
            targets
            and targets <= descendants[layer]
            and group.get("modelOutput") != ref
        ):
            return False
    return True


def _dependencies(key, node, nodes):
    errors.check_node_id(key)
    path = f"nodes.{key}"
    as_object(
        node,
        path,
        {"type", "inputs", "params", "name", "inputCount", "comments"},
        node_id=key,
    )
    errors.check_comments(node, node_id=key)
    errors.check_node_fields(key, node)
    inputs = as_object(node.get("inputs", {}), f"{path}.inputs", node_id=key)
    parents = []
    for port, value in inputs.items():
        if isinstance(value, list):
            for index, ref in enumerate(value):
                parents.append(errors.upstream(ref, nodes, key, port, index))
        else:
            parents.append(errors.upstream(value, nodes, key, port))
    as_object(node.get("params", {}), f"{path}.params", node_id=key)
    # 同一拼图的多个输出只算一个上游。按输入顺序去重，避免平行分支顺序漂移。
    return tuple(dict.fromkeys(parents))


def _validate_body(graph, *, draft, target=None, snapshot=False):
    fields = {"schemaVersion", "nodes", "layout", "groups"}
    if not snapshot:
        fields.update(("comments", "definitions"))
    as_object(graph, "工作流", fields)
    errors.check_comments(graph)
    errors.check_version(graph.get("schemaVersion"))
    nodes = as_object(graph.get("nodes"), "nodes")
    errors.check_nodes(nodes, draft=draft, target=target)
    dependencies = {key: _dependencies(key, node, nodes) for key, node in nodes.items()}

    layout = as_object(graph.get("layout", {}), "layout", nodes.keys())
    for key, point in layout.items():
        as_object(point, f"layout.{key}", {"x", "y"}, node_id=key)
        errors.check_position(point, f"layout.{key}", node_id=key)
    subtrees = errors.check_groups(graph["groups"], nodes) if "groups" in graph else {}

    groups = graph.get("groups", {})
    for key, group in groups.items():
        if "modelOutput" not in group:
            continue
        ref = group["modelOutput"]
        if (
            not isinstance(ref, str)
            or ref.partition(".")[2] != "fitted"
            or nodes.get(ref_id(ref), {}).get("type") != "table.Fit@1"
            or not group_output_public(key, ref, groups, nodes, subtrees)
        ):
            errors.invalid_model_output(key, group)

    with errors.checking_cycles():
        return list(TopologicalSorter(dependencies).static_order()), subtrees


def validate_graph(graph, *, draft=False, target=None) -> list[str]:
    """只按画布上的拼图排序。定义中的步骤不参与执行，也不能引用画布的连线。"""
    order, subtrees = _validate_body(graph, draft=draft, target=target)
    if "definitions" not in graph and not graph.get("groups"):
        return order

    # 先登记所有版本，再检查调用，允许引用排在后面的定义。
    versions = {}
    for key, number, snapshot in definitions.versions(graph.get("definitions", {})):
        with definitions.at_version(key, number):
            _, members = _validate_body(snapshot, draft=True, snapshot=True)
            root = definitions.check_root(snapshot, members)
            versions[key, number] = (root, snapshot["groups"], members)

    dependencies = {}
    for (key, number), (_, groups, members) in versions.items():
        with definitions.at_version(key, number):
            calls = definitions.check_calls(groups, members, versions)
            dependencies.setdefault(key, set()).update(calls)
    definitions.check_cycles(dependencies)
    definitions.check_calls(graph.get("groups", {}), subtrees, versions)
    return order
