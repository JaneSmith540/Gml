"""在 Python 脚本中调用拼图。读写目录由启动脚本的环境指定。"""

import os

from package.nodes.catalog import bind
from package.nodes.define.execute import define_model as define_model
from package.nodes.evaluate.execute import evaluate_table as evaluate_table
from package.nodes.expression.execute import expression as expression
from package.nodes.extract.execute import extract_features as extract_features
from package.nodes.first_rows.execute import first_rows as first_rows
from package.nodes.importance.execute import feature_importance as feature_importance
from package.nodes.infer.execute import infer_table as infer_table
from package.nodes.merge.execute import merge_columns as merge_columns
from package.nodes.mirror.execute import read_object
from package.nodes.operation.execute import sklearn_operation as sklearn_operation
from package.nodes.predict.execute import predict_table as predict_table
from package.nodes.prepare.execute import prepare_table as prepare_table
from package.nodes.select.execute import select_columns as select_columns
from package.nodes.similarity.execute import text_similarity as text_similarity
from package.nodes.split.execute import split_table as split_table
from package.nodes.stack.execute import stack_tables as stack_tables
from package.nodes.train.execute import fit_table as fit_table
from package.shared._error.custom import require
from package.shared._error.node import check_inputs, unknown_type


def custom(kind, /, *args, **kwargs):
    """类型和版本只从本机已登记的拼图中选择。"""
    if not isinstance(kind, str) or not kind.startswith("custom."):
        unknown_type(kind)
    spec, execute = bind(kind)
    positional = dict(zip(spec["inputs"], args))
    require(
        len(positional) == len(args) and positional.keys().isdisjoint(kwargs),
        "请为每个拼图输入提供一个值，参数请按名称填写。",
    )
    values = {**positional, **kwargs}
    check_inputs(
        {key: key for key in values if key not in spec["params"]}, spec["inputs"]
    )
    return execute(**values)


def data_object(*, object_id=""):
    """保留数据对象引用。执行镜像需要原工作台的对象栏。"""
    return read_object("data", object_id=object_id)


def model_object(*, object_id=""):
    """保留模型版本引用。执行镜像需要原工作台的对象栏。"""
    return read_object("model", object_id=object_id)


def read_table(*, file="", text_columns=""):
    """从 GML_DATA_DIR 读取文件，未设置时使用当前工作目录。"""
    _, read = bind("dataset.File@1", directory=os.environ.get("GML_DATA_DIR", "."))
    return read(file=file, text_columns=text_columns)


def export_table(
    data, template=None, *, filename="data.csv", id_column="", probability_columns=""
):
    """只向显式指定的 GML_OUTPUT_DIR 目录写入。"""
    _, write = bind("table.Export@1", output_directory=os.environ.get("GML_OUTPUT_DIR"))
    return write(
        data,
        template,
        filename=filename,
        id_column=id_column,
        probability_columns=probability_columns,
    )


def sklearn_dataset(*, dataset="load_iris", kwargs=None):
    """只在使用 sklearn 数据集时加载可选依赖。"""
    _, load = bind("dataset.Sklearn@1")
    return load(dataset=dataset, kwargs=kwargs)


# 公共调用名独立于底层函数的别名和目录绑定方式。
NAMES = {
    "object.Data@1": "data_object",
    "object.Model@1": "model_object",
    "dataset.File@1": "read_table",
    "dataset.Sklearn@1": "sklearn_dataset",
    "table.FirstRows@1": "first_rows",
    "table.SklearnOperation@1": "sklearn_operation",
    "table.Expression@1": "expression",
    "table.SelectColumns@1": "select_columns",
    "table.TextSimilarity@1": "text_similarity",
    "table.Split@1": "split_table",
    "table.ExtractFeatures@1": "extract_features",
    "table.Prepare@1": "prepare_table",
    "table.Stack@1": "stack_tables",
    "table.Merge@1": "merge_columns",
    "model.Define@1": "define_model",
    "table.Fit@1": "fit_table",
    "table.Infer@1": "infer_table",
    "table.Predict@1": "predict_table",
    "table.Evaluate@1": "evaluate_table",
    "table.FeatureImportance@1": "feature_importance",
    "table.Export@1": "export_table",
}
