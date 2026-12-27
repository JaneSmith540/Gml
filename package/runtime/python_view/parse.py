"""只读取受支持的赋值和字面量，不导入脚本，也不求值。"""

import ast
from copy import deepcopy

from package.nodes.catalog import bind
from package.shared._error import python_view as checks
from package.shared._error.workflow import check_node_id
from package.shared.protocol.workflow import check_graph_size, ref_id, validate_graph

from ..steps import NAMES
from .comments import attach_comments
from .generate import ESCAPE, HEADER, generate_python, variable

KINDS = {name: kind for kind, name in NAMES.items()}


def _key(name):
    key = checks.decode_id(name[len(ESCAPE) :]) if name.startswith(ESCAPE) else name
    check_node_id(key)
    if variable(key) != name:
        checks.invalid("请换一个变量名，ml 和 gml_id_ 前缀由 GML 使用。")
    return key


def _literal(node, depth=0):
    if depth > 64:
        checks.invalid("参数嵌套超过 64 层，请简化参数。")
    if isinstance(node, ast.Constant):
        checks.check_literal(node.value)
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (
            int,
            float,
        ):
            value = node.operand.value
            checks.check_literal(value)
            return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.List):
        return [_literal(item, depth + 1) for item in node.elts]
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                checks.invalid("字典的键需要是字符串。")
            if key.value in result:
                checks.invalid(f"字典中重复填写了「{key.value}」。")
            result[key.value] = _literal(value, depth + 1)
        return result
    checks.invalid("请直接填写参数值，参数中不能调用函数或使用表达式。")


def _input(value, nodes):
    port = ""
    if isinstance(value, ast.Attribute):
        port = "." + value.attr
        value = value.value
    if not isinstance(value, ast.Name):
        checks.invalid("输入请填写上游变量或出口，例如 split.first。")
    key = _key(value.id)
    if key not in nodes:
        checks.invalid(f"请先定义上游拼图「{key}」。")
    return key + port


def _node(call, nodes):
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "ml"
        and (call.func.attr in KINDS or call.func.attr == "custom")
    ):
        checks.invalid("请调用已登记的拼图函数，例如 ml.first_rows(source, count=3)。")
    positional = call.args
    if call.func.attr == "custom":
        kind = _literal(positional[0]) if positional else None
        if not isinstance(kind, str) or not kind.startswith("custom."):
            checks.invalid("请在第一个参数中指定自定义拼图类型和版本。")
        positional = positional[1:]
    else:
        kind = KINDS[call.func.attr]
    spec, _ = bind(kind)
    if len(positional) > len(spec["inputs"]):
        checks.invalid("只有上游输入可以省略参数名，其他参数请写成 名称=值。")
    args = dict(zip(spec["inputs"], positional))
    for arg in call.keywords:
        if arg.arg is None or arg.arg in args:
            checks.invalid("请写明每个参数名，并且只填写一次。")
        args[arg.arg] = arg.value
    inputs, params = {}, {}
    for name, value in args.items():
        if name in spec["inputs"]:
            inputs[name] = (
                [_input(item, nodes) for item in value.elts]
                if isinstance(value, ast.List)
                else _input(value, nodes)
            )
        else:
            params[name] = _literal(value)
    node = {"type": kind}
    if inputs:
        node["inputs"] = inputs
    if params:
        node["params"] = params
    return node


def _keep_interface(interface, unchanged_types):
    # 换成其他类型后，即使变量名没变，原端口和参数的含义也可能不同。
    kept = {}
    for section, entries in interface.items():
        fields = {
            ref: label
            for ref, label in entries.items()
            if ref_id(ref) in unchanged_types
        }
        if fields or not entries:
            kept[section] = fields
    return kept


def _keep_layout(graph, base):
    check_graph_size(base)
    validate_graph(base, draft=True)
    layout = {}
    unchanged_types = set()
    for key, node in graph["nodes"].items():
        prior = base["nodes"].get(key)
        if prior is None:
            continue
        if key in base.get("layout", {}):
            layout[key] = base["layout"][key].copy()
        if prior["type"] == node["type"]:
            unchanged_types.add(key)
            for field in ("name", "inputCount"):
                if field in prior:
                    node[field] = prior[field]
    if layout:
        graph["layout"] = layout

    if "definitions" in base:
        # 定义是独立的版本快照。Python 中的编辑只影响当前调用。
        graph["definitions"] = deepcopy(base["definitions"])

    if "groups" in base:
        # Python 视图只列出计算步骤。删除步骤后，空组合及其层级仍需保留。
        groups = base["groups"]
        retained = graph["nodes"].keys() | groups.keys()
        graph["groups"] = {}
        for key, group in groups.items():
            members = [item for item in group["members"] if item in retained]
            updated = {**group, "members": members}
            if interface := group.get("interface"):
                updated["interface"] = _keep_interface(interface, unchanged_types)
                if not updated["interface"]:
                    del updated["interface"]
            if (
                "modelOutput" in group
                and ref_id(group["modelOutput"]) not in unchanged_types
            ):
                del updated["modelOutput"]
            if call := group.get("call"):
                bindings = {
                    source: target
                    for source, target in call["bindings"].items()
                    if target in groups or target in unchanged_types
                }
                updated["call"] = {**call, "bindings": bindings}
            graph["groups"][key] = updated


def parse_python(source: str, *, base=None) -> dict:
    """把显式的 ml 函数调用转换成工作流，保留同一画布上未变的拼图信息。"""
    body = checks.statements(source)
    if (
        not body
        or not isinstance(body[0], ast.ImportFrom)
        or ast.unparse(body[0]) != HEADER
    ):
        checks.invalid(f"请用 {HEADER} 开头。", line=body[0].lineno if body else 1)
    nodes, lines = {}, {}
    for statement in body[1:]:
        with checks.at_line(statement.lineno):
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                checks.invalid("每步请用一个变量接收一块拼图的结果。")
            key = _key(statement.targets[0].id)
            if key in nodes:
                checks.invalid(f"变量「{key}」重复定义，请换一个变量名。")
            nodes[key] = _node(statement.value, nodes)
            lines[key] = statement.lineno
    graph = {"schemaVersion": 1, "nodes": nodes}
    attach_comments(source, body, graph)
    if base is not None:
        _keep_layout(graph, base)
    # 复用生成方向的端口和参数检查，确保应用后的画布能再次打开。
    with checks.at_line(lines):
        generate_python(graph)
    return graph
