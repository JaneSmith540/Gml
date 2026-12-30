"""同一工作流连续运行时复用未变化的上游结果。"""

from dataclasses import dataclass
from functools import cached_property
import json
from os import fstat

import polars as pl

from package.nodes.catalog import active_params
from package.nodes.export.definition import TYPE as EXPORT
from package.shared._error.files import open_table
from package.shared._error.preview import columns_unavailable, export_in_path
from package.shared.ml.tasks import quantile_column
from package.shared.preprocessing import Prepared
from package.shared.protocol.workflow import check_graph_size, ref_id, validate_graph
from package.shared._error.node import require_target

from .run import _read_output, _run


@dataclass
class _Entry:
    config: str
    stamp: tuple | None
    value: object


def _config(node):
    # 将嵌套参数和接线保存为快照，调用方可以继续原地编辑工作流。
    fields = node["type"], node.get("inputs", {}), active_params(node)
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def _depends_on(node, changed):
    return any(
        ref_id(ref) in changed
        for value in node.get("inputs", {}).values()
        for ref in (value if isinstance(value, list) else [value])
    )


def _file_stamp(directory, node):
    if node["type"] == "dataset.File@1":
        with open_table(directory, node.get("params", {}).get("file", "")) as stream:
            info = fstat(stream.fileno())
            return (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )


class WorkflowSession:
    """串行运行一个工作流。返回的对象供读取，修改输入后重新运行即可更新结果。"""

    def __init__(self, directory=None, output_directory=None, *, object_reader=None):
        self.directory = directory
        self.output_directory = output_directory
        self._object_reader = object_reader
        self.clear()

    def clear(self):
        """释放保留的结果。下次运行会重新读取文件或生成样本。"""
        self._cache: dict[str, _Entry] = {}
        self.last_values: dict[str, object] = {}
        self.executed: list[str] = []
        self.reused: list[str] = []

    def run(self, graph: dict, *, target: str):
        """在执行器完成接线检查后，逐个复用或计算目标所需的拼图。"""
        return self._execute(graph, target)

    def run_all(self, graph: dict) -> dict:
        """执行所有分支，按依赖顺序返回每个拼图的结果。"""
        return self._execute(graph, None, all_nodes=True)

    def columns(self, graph: dict, *, target: str) -> dict:
        """运行到所选上游，仅返回可选列名与已指定的目标列。"""
        value = self._execute(graph, target, reading_columns=True)
        return self._column_info(value) or columns_unavailable(ref_id(target))

    @staticmethod
    def _column_info(value):
        if isinstance(value, pl.DataFrame):
            result = {
                "columns": value.columns,
                "numericColumns": [
                    c for c, dtype in value.schema.items() if dtype.is_numeric()
                ],
            }
            if levels := getattr(value, "quantiles", ()):
                result["quantileColumns"] = [quantile_column(q) for q in levels]
            if labels := getattr(value, "labels", ()):
                result["labels"] = list(labels)
                result["task"] = value.task
            if target_name := getattr(value, "target", ""):
                result["defaultTarget"] = target_name
            return result
        if isinstance(value, Prepared):
            return {
                "columns": value.train.columns,
                "numericColumns": [
                    c for c, dtype in value.train.schema.items() if dtype.is_numeric()
                ],
                "target": value.target,
                "rawColumns": value.data.columns,
            }

    def cached_columns(self, graph, target):
        """只查看依赖仍有效的缓存。不能访问尚未计算的延迟出口。"""
        check_graph_size(graph)
        require_target(target)
        end, _, output = target.partition(".")
        order = validate_graph(graph, target=end)
        nodes = graph["nodes"]
        needed = {end}
        for key in reversed(order):
            if key not in needed:
                continue
            node = nodes[key]
            entry = self._cache.get(key)
            if (
                entry is None
                or entry.config != _config(node)
                or entry.stamp != _file_stamp(self.directory, node)
            ):
                return None
            for value in node.get("inputs", {}).values():
                needed.update(
                    ref_id(v) for v in (value if isinstance(value, list) else [value])
                )
        value = self._cache[end].value
        if output and not (isinstance(value, Prepared) and output == "prepared"):
            value = vars(value).get(output) if hasattr(value, "__dict__") else None
        return self._column_info(value)

    def _execute(self, graph, target, *, all_nodes=False, reading_columns=False):
        self.executed = []
        self.reused = []
        self.last_values = {}
        observed = {}
        staged = {}

        def wrap(key, fn, cacheable):
            node = graph["nodes"][key]
            # 在生成执行计划时检查整条依赖链，不能为列名查询写出文件。
            if reading_columns and node["type"] == EXPORT:
                export_in_path(key)

            def compute(**kwargs):
                config = _config(node)
                stamp = _file_stamp(self.directory, node)
                cached = self._cache.get(key)
                if (
                    cacheable
                    and cached is not None
                    and cached.config == config
                    and cached.stamp == stamp
                    and not _depends_on(node, self.executed)
                ):
                    self.reused.append(key)
                    result = cached.value
                else:
                    self.executed.append(key)
                    result = fn(**kwargs)
                    if cacheable:
                        staged[key] = _Entry(config, stamp, result)
                if not reading_columns:
                    observed[key] = result
                return result

            return compute

        def read_output(key, value, name):
            # 即使训练结果来自缓存，首次读取预测表仍可能触发折外预测。
            if isinstance(getattr(type(value), name, None), cached_property):
                ref = f"{key}.{name}"
                if ref not in self.executed and ref not in self.reused:
                    log = self.reused if name in vars(value) else self.executed
                    log.append(ref)
            return _read_output(key, value, name)

        result, order = _run(
            graph,
            target,
            self.directory,
            self.output_directory,
            wrap,
            read_output,
            all_nodes=all_nodes,
            object_reader=self._object_reader,
        )
        # 只在所有计算和出口读取都成功后提交。未运行的分支也要丢弃已变化上游的结果。
        changed = set(self.executed)
        for key in order:
            if key in changed:
                continue
            cached = self._cache.get(key)
            node = graph["nodes"][key]
            if (
                cached is None
                or cached.config != _config(node)
                or _depends_on(node, changed)
            ):
                changed.add(key)
            else:
                staged[key] = cached
        self._cache = staged
        # 只向对象栏提供成功运行实际经过的节点，保留完整结果，不读取延迟出口。
        self.last_values = {key: observed[key] for key in order if key in observed}
        return result
