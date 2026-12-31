"""校验工作流并生成可解压运行的 ZIP。打包时只读拼图声明和源码。"""

import json
from pathlib import Path
import tomllib
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from package.nodes.catalog import bind, resolve_inputs
from package.nodes.custom import current_pieces
from package.nodes.mirror.definition import MIRROR_KINDS
from package.runtime.python_view import generate_python
from package.shared._error import bundle as checks
from package.shared._error.export import csv_name
from package.shared._error.files import check_table_name
from package.shared._error.mirror import reject_bundle
from package.shared._error.node import at_node, check_inputs
from package.shared._error.sklearn import check_arguments
from package.shared.protocol.workflow import validate_graph

ROOT = Path(__file__).resolve().parents[3]
SKLEARN = {
    "dataset.Sklearn@1",
    "table.SklearnOperation@1",
    "table.Split@1",
    "table.ExtractFeatures@1",
    "table.Prepare@1",
    "model.Define@1",
    "table.Fit@1",
    "table.Infer@1",
    "table.Evaluate@1",
    "table.FeatureImportance@1",
}


def _sources():
    # 清单独立于工作流参数。禁止把同目录中的测试、缓存或本地文件带进运行包。
    modules = {
        "": "__init__",
        "runtime": "__init__ preview steps",
        "runtime/engine": "__init__ run session",
        "nodes": "__init__ catalog",
        "nodes/extract": "__init__ definition execute",
        "nodes/operation": (
            "__init__ composition definition encoding estimators execute features preview registry transform"
        ),
        "nodes/mirror": "__init__ definition execute",
        "shared": (
            "__init__ estimators expressions folds forecasting importance model_options prediction preprocessing rows submission "
            "profile scaling table_preview tasks training validation"
        ),
        "shared/ml": "__init__ metrics modalities registry specs tasks",
        "shared/ml/providers": "__init__ sklearn sklearn_composite sklearn_fields time_series",
        "shared/protocol": "__init__ data model ports workflow",
        "shared/_error": (
            "__init__ base bundle custom data_contract definitions evaluate export expression "
            "files folds forecasting importance json merge mirror missing model_contract model_options node operation parameters prediction prepare "
            "preview profile select similarity sklearn sklearn_table split stack submission tasks "
            "train validation workflow"
        ),
    }
    for group, names in modules.items():
        for name in names.split():
            yield (Path("package") / group / f"{name}.py").as_posix()
    for node in (
        "custom define evaluate export expression file first_rows importance infer merge predict prepare "
        "select similarity sklearn split stack train"
    ).split():
        for module in ("__init__", "definition", "execute", "preview"):
            yield f"package/nodes/{node}/{module}.py"
    yield "package/nodes/sklearn/table.py"
    yield "package/nodes/split/folds.py"


def _check_graph(graph):
    # Python 视图允许缺少输入的草稿。运行包要求每条分支都已接好。
    source = generate_python(graph)
    nodes = graph["nodes"]
    reject_bundle(
        {
            key: node.get("params", {}).get("object_id")
            for key, node in nodes.items()
            if node["type"] in MIRROR_KINDS
        }
    )
    for key in validate_graph(graph):
        with at_node(key):
            node = nodes[key]
            spec, _ = bind(node["type"])
            check_inputs(
                resolve_inputs(node, nodes),
                spec["inputs"],
                spec.get("optionalInputs", ()),
                spec.get("multipleInputs"),
            )
            params = node.get("params", {})
            if node["type"] == "dataset.File@1":
                check_table_name(params.get("file", ""))
            elif node["type"] == "table.Export@1":
                csv_name(params.get("filename", "data.csv"))
            elif node["type"] == "dataset.Sklearn@1":
                from package.nodes.sklearn.definition import FUNCTIONS

                check_arguments(
                    params.get("dataset", "load_iris"),
                    params.get("kwargs", {}),
                    FUNCTIONS,
                )
    return source


def _write_runtime(archive, types):
    for path in _sources():
        archive.write(checks.source_file(ROOT, path), path)
    for path, name in (
        ("package/runtime/bundle/runner.py", "run.py"),
        ("docs/bundle.md", "README.md"),
        ("LICENSE", "LICENSE"),
    ):
        archive.write(checks.source_file(ROOT, path), name)

    with checks.source_file(ROOT, "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    packages = list(project["dependencies"])
    if types & SKLEARN:
        packages.extend(project["optional-dependencies"]["sklearn"])
    pieces = current_pieces()
    for index, kind in enumerate(sorted(types & pieces.keys()), 1):
        piece = pieces[kind]
        archive.writestr(f"pieces/piece_{index}.py", piece.source)
        packages.extend(piece.requirements)
    archive.writestr("requirements.txt", "\n".join(dict.fromkeys(packages)) + "\n")


def build_bundle(graph: dict, directory) -> dict[str, str]:
    """由调用方提供下载目录。文件名只由服务生成。"""
    source = _check_graph(graph)
    types = {node["type"] for node in graph["nodes"].values()}
    filename = f"{uuid4().hex}.zip"
    with (
        checks.packaging(),
        ZipFile(Path(directory) / filename, "x", ZIP_DEFLATED) as archive,
    ):
        _write_runtime(archive, types)
        archive.writestr(
            "workflow.gml.json", json.dumps(graph, ensure_ascii=False, indent=2)
        )
        archive.writestr("workflow.py", source)
    return {"file": filename}
