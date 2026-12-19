"""从目标向上找依赖，再按拓扑顺序创建 Dask 任务。"""

from dask import delayed

from package.nodes.catalog import bind
from package.shared._error import NodeError
from package.shared.protocol.workflow import check_graph_size, validate_graph


def _prepare(key, node, directory):
    try:
        spec, fn = bind(node["type"], directory)
    except ValueError as exc:
        raise NodeError(key, str(exc)) from exc

    inputs = node.get("inputs", {})
    params = node.get("params", {})
    for port in spec["inputs"]:
        if port not in inputs:
            raise NodeError(key, f"缺少输入 {port}，请连接上游拼图")
    for port, ref in inputs.items():
        if port not in spec["inputs"]:
            raise NodeError(key, f"没有输入端口 {port}")
        if isinstance(ref, list):
            raise NodeError(key, f"的输入 {port} 只接收一张表")
        if "." in ref:
            raise NodeError(
                key, f"引用了 {ref}，当前表格拼图只有默认输出，请直接填写拼图 ID"
            )

    for name, value in params.items():
        field = spec["params"].get(name)
        if field is None:
            raise NodeError(key, f"没有参数 {name}")
        if field["kind"] == "int" and (type(value) is not int or value < field["min"]):
            raise NodeError(
                key, f"的「{field['label']}」需要不小于 {field['min']} 的整数"
            )
    return fn, inputs, params


def _execute(key, fn, inputs, params):
    try:
        return fn(**inputs, **params)
    except IndexError as exc:
        raise NodeError(
            key, "读取数据时下标越界，请检查样本数、特征数和输入表的大小"
        ) from exc
    except (TypeError, ValueError) as exc:
        raise NodeError(key, str(exc)) from exc


def run(graph: dict, *, target: str, directory=None):
    """返回目标拼图的表格。无关分支不加载数据，也无需安装它们的可选依赖。"""
    check_graph_size(graph)
    if not isinstance(target, str):
        raise ValueError("target 必须是已有拼图的 ID")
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
