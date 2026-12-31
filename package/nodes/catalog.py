"""按版本从内置拼图和本机已登记的拼图中取出执行入口。工作流不能指定 Python 路径。"""

from functools import partial
from importlib.util import find_spec

from package.shared._error.node import importing_sklearn, unknown_type

from .custom import current_pieces
from .define import definition as define
from .define.execute import define_model
from .evaluate import definition as evaluate
from .evaluate.execute import evaluate_table
from .export import definition as export
from .export.execute import export_table
from .expression import definition as formula
from .expression.execute import expression
from .extract import definition as extract
from .extract.execute import extract_features
from .file import definition as local
from .file.execute import read_table
from .first_rows import definition as sample
from .first_rows.execute import first_rows
from .importance import definition as importance
from .importance.execute import feature_importance
from .infer import definition as infer
from .infer.execute import infer_table
from .merge import definition as merge
from .merge.execute import merge_columns
from .mirror.definition import MIRROR_KINDS, SPECS
from .mirror.execute import read_object
from .operation import definition as operation
from .operation.execute import sklearn_operation
from .predict import definition as predict
from .predict.execute import predict_table
from .prepare import definition as prepare
from .prepare.execute import prepare_table
from .select import definition as select
from .select.execute import select_columns
from .similarity import definition as similarity
from .similarity.execute import text_similarity
from .split import definition as split
from .split.execute import split_table
from .stack import definition as stack
from .stack.execute import stack_tables
from .train import definition as train
from .train.execute import fit_table


def _builtins(directory=None, output_directory=None):
    builtins = {
        node.TYPE: (node.SPEC, fn)
        for node, fn in (
            (local, partial(read_table, directory=directory)),
            (export, partial(export_table, output_directory=output_directory)),
            (sample, first_rows),
            (operation, sklearn_operation),
            (formula, expression),
            (select, select_columns),
            (similarity, text_similarity),
            (extract, extract_features),
            (prepare, prepare_table),
            (split, split_table),
            (stack, stack_tables),
            (merge, merge_columns),
            (define, define_model),
            (train, fit_table),
            (infer, infer_table),
            (predict, predict_table),
            (evaluate, evaluate_table),
            (importance, feature_importance),
        )
    }
    for key, kind in MIRROR_KINDS.items():
        builtins[key] = SPECS[key], partial(read_object, kind)
    return builtins


def _connect_operations(params):
    """只在安装了算法处理拼图时提供入口，不修改全局的任务声明。"""
    field = operation.SPEC["params"]["method"]
    piece = operation.SPEC["label"]
    catalog = params["algorithm"]["searchCatalog"]
    links = catalog["taskPieces"]
    groups = field["tasks"]
    # 近邻搜索提供检索任务的一种实现。其他同名任务可直接关联。
    for task in groups:
        links["retrieval" if task == "neighbors" else task] = piece
    for name in (*groups.values(), *field["options"]):
        links[name.lower()] = piece
    families = params["task"]["families"]
    params["task"] = {
        **params["task"],
        "families": [
            {**item, "piece": piece} if links.get(item["id"]) == piece else item
            for item in families
        ],
    }


def specifications():
    """只列出已安装的拼图。读取声明不运行数据源。"""
    has_sklearn = find_spec("sklearn") is not None
    fit = train.with_estimators(include_tabular=has_sklearn)
    if has_sklearn:
        _connect_operations(fit["params"])
    for key, (spec, _) in _builtins().items():
        if key == operation.TYPE and not has_sklearn:
            continue
        if key == train.TYPE:
            spec = fit
        elif key == define.TYPE:
            spec = {**spec, "params": {k: fit["params"][k] for k in spec["params"]}}
        yield key, spec
    for key, piece in current_pieces().items():
        yield key, piece.spec
    if has_sklearn:
        yield "dataset.Sklearn@1", bind("dataset.Sklearn@1")[0]


def active_params(node):
    """接入模型定义时，保留训练拼图的原设置供断开后恢复，运行和缓存只看生效项。"""
    params = node.get("params", {})
    if node["type"] == train.TYPE and "definition" in node.get("inputs", {}):
        return {
            key: value
            for key, value in params.items()
            if key not in define.SPEC["params"]
        }
    return params


def resolve_inputs(node, nodes):
    """「预测验证集」引用训练拼图或其模型出口时，读取同一次训练的预测表。"""
    inputs = node.get("inputs", {})
    if node["type"] == predict.TYPE and isinstance(inputs.get("data"), str):
        ref = inputs["data"]
        key = ref.partition(".")[0]
        if nodes[key]["type"] == train.TYPE and ref in (key, f"{key}.fitted"):
            return {**inputs, "data": f"{key}.predictions"}
    return inputs


def bind(kind: str, directory=None, *, output_directory=None):
    """按需加载可选依赖。文件目录由运行方绑定，不属于拼图参数。"""
    builtins = _builtins(directory, output_directory)
    if kind in builtins:
        return builtins[kind]
    if kind == "dataset.Sklearn@1":
        with importing_sklearn():
            from .sklearn.definition import SPEC
            from .sklearn.execute import sklearn_dataset
        return SPEC, sklearn_dataset
    if kind.startswith("custom.") and (piece := current_pieces().get(kind)):
        return piece.spec, piece.execute
    unknown_type(kind)
