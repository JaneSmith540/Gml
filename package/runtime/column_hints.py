"""只从表头和确定的列变换推导候选项，不执行工作流。"""

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import polars as pl

from package.nodes.file.execute import image_columns
from package.nodes.select.execute import select_columns
from package.nodes.similarity import definition as similarity
from package.shared._error.files import open_table
from package.shared._error.node import require_target
from package.shared._error.prepare import valid_labels
from package.shared._error.split import split_columns
from package.shared.protocol.workflow import check_graph_size, ref_id, validate_graph
from package.shared.rows import DataSlice, changed_columns


@lru_cache(maxsize=6)
def _builtin(name):
    # 只允许随 sklearn 安装的六个小数据集，复用实际的列命名规则。
    from package.nodes.sklearn.execute import sklearn_dataset

    return sklearn_dataset(dataset=name).schema


def _source(kind, params, directory):
    if kind == "dataset.Sklearn@1":
        name = params.get("dataset", "load_iris")
        local = (
            "load_iris",
            "load_wine",
            "load_breast_cancer",
            "load_digits",
            "load_diabetes",
            "load_linnerud",
        )
        if name in local and not params.get("kwargs") and find_spec("sklearn"):
            return _builtin(name)
    if kind == "dataset.File@1":
        name = params.get("file", "")
        with open_table(directory, name) as stream:
            suffix = Path(name).suffix.lower()
            if suffix in (".csv", ".tsv"):
                sep = "\t" if suffix == ".tsv" else ","
                names = (
                    pl.scan_csv(stream, separator=sep, infer_schema=False)
                    .collect_schema()
                    .names()
                )
                return dict.fromkeys(names, pl.Null)
            if suffix == ".zip":
                return dict.fromkeys(image_columns(stream), pl.Null)
            if suffix == ".parquet":
                return pl.read_parquet_schema(stream)


def infer_columns(graph, target, directory):
    """未知的输出结构交给用户决定是否运行，包括预测、表达式和自定义拼图。"""
    check_graph_size(graph)
    require_target(target)
    validate_graph(graph, target=ref_id(target))
    nodes = graph["nodes"]

    def resolve(ref):
        key, _, output = ref.partition(".")
        node = nodes[key]
        kind = node["type"]
        params = node.get("params", {})
        if kind.startswith("dataset."):
            schema = _source(kind, params, directory)
            if schema:
                return DataSlice(schema=schema)
            return None
        features = kind in ("table.ExtractFeatures@1", "table.Prepare@1")
        if features and output not in ("", "prepared"):
            return None
        if not features and kind not in (
            "table.Split@1",
            "table.FirstRows@1",
            "table.SelectColumns@1",
            similarity.TYPE,
        ):
            return None
        parent = node.get("inputs", {}).get("data")
        if not isinstance(parent, str):
            return None
        data = resolve(parent)
        if data is None:
            return None
        if isinstance(data, dict):
            return data if kind == "table.Prepare@1" else None
        if kind == "table.FirstRows@1":
            return data
        if kind == "table.SelectColumns@1":
            return select_columns(data, columns=params.get("columns"))
        if kind == similarity.TYPE:
            if any(name in data for name in similarity.OUTPUT_COLUMNS):
                return None
            extra = [
                pl.Series(name, dtype=pl.Null) for name in similarity.OUTPUT_COLUMNS
            ]
            return changed_columns(data, data.hstack(extra))
        label = params.get("target", "")
        if kind == "table.Split@1" and output in ("first", "second"):
            names = split_columns(data, label, params.get("exclude", ""))
            schema = data.schema
            result = DataSlice(schema={name: schema[name] for name in names})
            result.target = label
            return result
        if features:
            # 编码后的特征可能依赖数据值，只能确定已锁定的目标列。
            if label == "":
                label = data.target or ("target" if "target" in data else "")
            if isinstance(label, str):
                if not label or label in data:
                    return {"columns": [], "target": label, "rawColumns": data.columns}
            elif valid_labels(label) and all(name in data for name in label):
                return {"columns": [], "target": label, "rawColumns": data.columns}

    result = resolve(target)
    if isinstance(result, pl.DataFrame):
        info = {"columns": result.columns}
        if pl.Null not in result.dtypes:
            info["numericColumns"] = [
                c for c, dtype in result.schema.items() if dtype.is_numeric()
            ]
        if result.target:
            info["defaultTarget"] = result.target
        return info
    return result
