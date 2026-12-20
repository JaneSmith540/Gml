"""从目标向上找依赖，再按拓扑顺序创建 Dask 任务。"""

from collections.abc import Callable
from dataclasses import dataclass

from dask import delayed

from package.nodes.catalog import bind
from package.shared._error.node import (
    at_node,
    check_inputs,
    check_output,
    require_target,
)
from package.shared._error.parameters import check_parameters
from package.shared.protocol.workflow import check_graph_size, ref_id, validate_graph


@dataclass
class _Step:
    fn: Callable
    inputs: dict
    params: dict
    outputs: dict
    default_output: str | None


def _prepare(key, node, directory) -> _Step:
    with at_node(key):
        spec, fn = bind(node["type"], directory)
        inputs = node.get("inputs", {})
        params = node.get("params", {})
        check_inputs(
            inputs,
            spec["inputs"],
            spec.get("optionalInputs", ()),
            spec.get("multipleInputs"),
        )
        check_parameters(params, spec["params"])
        return _Step(
            fn, inputs, params, spec.get("outputs", {}), spec.get("defaultOutput")
        )


def _execute(key, fn, inputs, params):
    with at_node(key):
        return fn(**inputs, **params)


def _read_output(key, result, name):
    # 按需生成的输出也可能报错，例如没有用于验证的表。
    with at_node(key):
        return getattr(result, name)


def _output(ref, tasks, plan, port=None):
    if isinstance(ref, list):
        return [_output(item, tasks, plan, port) for item in ref]
    parent, dot, name = ref.partition(".")
    step = plan[parent]
    if not dot and port is not None and step.default_output:
        name = step.default_output
        ref = f"{parent}.{name}"
    check_output(ref, step.outputs, port)
    result = tasks[parent]
    return delayed(_read_output)(parent, result, name) if name else result


def run(graph: dict, *, target: str, directory=None):
    """运行到指定拼图或出口。多个出口共用同一个上游任务。"""
    check_graph_size(graph)
    require_target(target)
    end = ref_id(target)
    order = validate_graph(graph, target=end)
    needed = {end}
    plan = {}
    for key in reversed(order):
        if key in needed:
            step = _prepare(key, graph["nodes"][key], directory)
            plan[key] = step
            for value in step.inputs.values():
                refs = value if isinstance(value, list) else [value]
                needed.update(ref_id(ref) for ref in refs)

    tasks = {}
    for key in order:
        if key in plan:
            step = plan[key]
            with at_node(key):
                inputs = {
                    port: _output(ref, tasks, plan, port)
                    for port, ref in step.inputs.items()
                }
            tasks[key] = delayed(_execute, pure=False)(
                key, step.fn, inputs, step.params
            )
    with at_node(end):
        result = _output(target, tasks, plan)
    return result.compute(scheduler="synchronous")
