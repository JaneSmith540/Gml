"""从目标向上找依赖，再按拓扑顺序创建 Dask 任务。"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from dask import compute, delayed

from package.nodes.catalog import active_params, bind, resolve_inputs
from package.nodes.importance.definition import TYPE as IMPORTANCE
from package.nodes.mirror.definition import MIRROR_KINDS
from package.shared._error.node import (
    at_node,
    check_connection,
    check_inputs,
    check_output,
    require_target,
)
from package.shared._error.parameters import check_parameters
from package.shared.protocol.ports import Ports
from package.shared.protocol.workflow import check_graph_size, ref_id, validate_graph


@dataclass
class _Step:
    fn: Callable
    inputs: dict
    params: dict
    outputs: dict
    default_output: str | None
    ports: Ports
    cacheable: bool


def _prepare(key, nodes, directory, output_directory, object_reader) -> _Step:
    with at_node(key):
        node = nodes[key]
        spec, fn = bind(node["type"], directory, output_directory=output_directory)
        inputs = resolve_inputs(node, nodes)
        params = active_params(node)
        check_inputs(
            inputs,
            spec["inputs"],
            spec.get("optionalInputs", ()),
            spec.get("multipleInputs"),
        )
        check_parameters(params, spec["params"])
        if node["type"] == IMPORTANCE and params.get("method", "native") == "native":
            # 保留画布接线供切换方法时复用。读取权重不应触发验证表的延迟预测。
            inputs = {"model": inputs["model"]}
        if node["type"] in MIRROR_KINDS:
            # 先核对所有需要的镜像，缺失时不能让另一条分支先写文件或训练。
            value = fn(reader=object_reader, **params)

            def resolved():
                return value

            fn, params = resolved, {}
        return _Step(
            fn,
            inputs,
            params,
            spec.get("outputs", {}),
            spec.get("defaultOutput"),
            Ports.from_spec(spec),
            spec.get("cache", not spec["inputs"]),
        )


def _execute(key, fn, inputs, params):
    with at_node(key):
        return fn(**inputs, **params)


def _read_output(key, result, name):
    # 按需生成的输出也可能报错，例如没有用于验证的表。
    with at_node(key):
        return getattr(result, name)


def _output(ref, tasks, plan, read_output, port=None, receiver=None):
    if isinstance(ref, list):
        return [_output(item, tasks, plan, read_output, port, receiver) for item in ref]
    parent, dot, name = ref.partition(".")
    step = plan[parent]
    if not dot and port is not None and step.default_output:
        name = step.default_output
        ref = f"{parent}.{name}"
    check_output(ref, step.outputs, port)
    if receiver is not None:
        check_connection(
            receiver,
            port,
            step.ports.outputs[name or "output"],
            ref,
            advisory=step.ports.advisory,
            warn=True,
        )
    result = tasks[parent]
    return delayed(read_output)(parent, result, name) if name else result


def run(graph: dict, *, target: str, directory=None, output_directory=None):
    """按需执行到指定出口。由调用方分别提供读取和导出目录。"""
    result, _ = _run(graph, target, directory, output_directory)
    return result


def _run(
    graph,
    target,
    directory,
    output_directory,
    wrap=None,
    read_output=_read_output,
    *,
    all_nodes=False,
    object_reader=None,
):
    check_graph_size(graph)
    if not all_nodes:
        require_target(target)
    end = None if all_nodes else ref_id(target)
    order = validate_graph(graph, target=end)
    needed = set(order) if all_nodes else {end}
    plan = {}
    # 同一次运行中，多个镜像共享同一份对象。下次运行仍需确认对象可用。
    reader = cache(object_reader) if object_reader is not None else None
    for key in reversed(order):
        if key in needed:
            step = _prepare(key, graph["nodes"], directory, output_directory, reader)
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
                    port: _output(ref, tasks, plan, read_output, port, step.ports)
                    for port, ref in step.inputs.items()
                }
            fn = step.fn if wrap is None else wrap(key, step.fn, step.cacheable)
            tasks[key] = delayed(_execute, pure=False)(key, fn, inputs, step.params)
    if all_nodes:
        # 一次提交整张任务图，共用上游只计算一次，导出拼图也只写一次。
        values = compute(*tasks.values(), scheduler="synchronous")
        return dict(zip(tasks, values, strict=True)), order
    with at_node(end):
        result = _output(target, tasks, plan, read_output)
    return result.compute(scheduler="synchronous"), order
