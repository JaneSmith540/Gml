"""从目标向上找依赖，再按拓扑顺序创建 Dask 任务。"""

from dask import delayed

from package.nodes.catalog import bind
from package.shared._error.node import at_node, check_inputs, require_target
from package.shared._error.parameters import check_parameters
from package.shared.protocol.workflow import check_graph_size, validate_graph


def _prepare(key, node, directory):
    with at_node(key):
        spec, fn = bind(node["type"], directory)
        inputs = node.get("inputs", {})
        params = node.get("params", {})
        check_inputs(inputs, spec["inputs"])
        check_parameters(params, spec["params"])
        return fn, inputs, params


def _execute(key, fn, inputs, params):
    with at_node(key):
        return fn(**inputs, **params)


def run(graph: dict, *, target: str, directory=None):
    """返回目标拼图的表格。无关分支不加载数据，也无需安装它们的可选依赖。"""
    check_graph_size(graph)
    require_target(target)
    order = validate_graph(graph, target=target)
    needed = {target}
    plan = {}
    for key in reversed(order):
        if key in needed:
            plan[key] = _prepare(key, graph["nodes"][key], directory)
            needed.update(plan[key][1].values())

    tasks = {}
    for key in order:
        if key in plan:
            fn, refs, params = plan[key]
            inputs = {port: tasks[ref] for port, ref in refs.items()}
            tasks[key] = delayed(_execute, pure=False)(key, fn, inputs, params)
    return tasks[target].compute(scheduler="synchronous")
