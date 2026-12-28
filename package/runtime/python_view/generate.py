"""将画布草稿按依赖顺序写成 Python 赋值语句。"""

import keyword
from unicodedata import normalize

from package.nodes.catalog import active_params, bind, resolve_inputs
from package.nodes.custom.definition import check_values
from package.nodes.mirror.definition import MIRROR_KINDS
from package.shared._error.mirror import check_id
from package.shared._error.node import at_node, check_connection, check_output
from package.shared._error.parameters import check_parameters
from package.shared._error.python_view import check_literal, check_port
from package.shared.protocol.ports import Ports
from package.shared.protocol.workflow import check_graph_size, validate_graph

from ..steps import NAMES
from .comments import with_comments

HEADER = "from package.runtime import steps as ml"
ESCAPE = "gml_id_"


def variable(key):
    # Python 会规范化标识符。编码非规范写法和保留名称，避免两个 ID 共用一个变量。
    if (
        key.isidentifier()
        and not keyword.iskeyword(key)
        and normalize("NFKC", key) == key
        and key != "ml"
        and not key.startswith(("__", ESCAPE))
    ):
        return key
    return ESCAPE + key.encode().hex()


def _reference(ref, sources, receiver, port):
    if isinstance(ref, list):
        items = [_reference(item, sources, receiver, port) for item in ref]
        return "[" + ", ".join(items) + "]"
    key, dot, name = ref.partition(".")
    spec, ports = sources[key]
    if dot or "defaultOutput" not in spec:
        check_output(ref, spec.get("outputs", {}), port)
    check_connection(
        receiver,
        port,
        ports.outputs[name or ports.default],
        ref,
        advisory=ports.advisory,
    )
    return variable(key) + dot + name


def generate_python(graph: dict) -> str:
    """只检查声明和接线，允许草稿暂时缺少输入。"""
    check_graph_size(graph)
    order = validate_graph(graph, draft=True)
    nodes = graph["nodes"]
    sources = {}
    lines = [*with_comments(HEADER, graph), ""]
    for key in order:
        with at_node(key):
            node = nodes[key]
            spec, _ = bind(node["type"])
            ports = Ports.from_spec(spec)
            sources[key] = spec, ports
            args = []
            for name, refs in resolve_inputs(node, nodes).items():
                check_port(spec, name, refs)
                args.append(f"{name}={_reference(refs, sources, ports, name)}")
            params = node.get("params", {})
            custom = node["type"].startswith("custom.")
            validate = check_values if custom else check_parameters
            validate(active_params(node), spec["params"])
            if node["type"] in MIRROR_KINDS:
                check_id(params.get("object_id"))
            for name, value in params.items():
                check_literal(value)
                args.append(f"{name}={value!r}")
            if custom:
                call = "custom"
                args.insert(0, repr(node["type"]))
            else:
                call = NAMES[node["type"]]
            lines.extend(
                with_comments(f"{variable(key)} = ml.{call}({', '.join(args)})", node)
            )
    lines.extend(graph.get("comments", {}).get("after", []))
    return "\n".join(lines) + "\n"
