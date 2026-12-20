"""只从内置拼图中按版本取出执行入口。工作流不能指定 Python 路径。"""

from functools import partial

from package.shared._error.node import importing_sklearn, unknown_type

from .evaluate import definition as evaluate
from .evaluate.execute import evaluate_table
from .export import definition as export
from .export.execute import export_table
from .expression import definition as formula
from .expression.execute import expression
from .file import definition as local
from .file.execute import read_table
from .first_rows import definition as sample
from .first_rows.execute import first_rows
from .infer import definition as infer
from .infer.execute import infer_table
from .merge import definition as merge
from .merge.execute import merge_columns
from .predict import definition as predict
from .predict.execute import predict_table
from .prepare import definition as prepare
from .prepare.execute import prepare_table
from .profile import definition as profile
from .profile.execute import profile_table
from .select import definition as select
from .select.execute import select_columns
from .split import definition as split
from .split.execute import split_table
from .stack import definition as stack
from .stack.execute import stack_tables
from .train import definition as train
from .train.execute import fit_table


def bind(kind: str, directory=None, *, output_directory=None):
    """按需加载可选依赖。文件目录由运行方绑定，不属于拼图参数。"""
    if kind == local.TYPE:
        return local.SPEC, partial(read_table, directory=directory)
    if kind == export.TYPE:
        return export.SPEC, partial(export_table, output_directory=output_directory)
    if kind == sample.TYPE:
        return sample.SPEC, first_rows
    if kind == profile.TYPE:
        return profile.SPEC, profile_table
    if kind == formula.TYPE:
        return formula.SPEC, expression
    if kind == select.TYPE:
        return select.SPEC, select_columns
    if kind == prepare.TYPE:
        return prepare.SPEC, prepare_table
    if kind == split.TYPE:
        return split.SPEC, split_table
    if kind == stack.TYPE:
        return stack.SPEC, stack_tables
    if kind == merge.TYPE:
        return merge.SPEC, merge_columns
    if kind == train.TYPE:
        return train.SPEC, fit_table
    if kind == infer.TYPE:
        return infer.SPEC, infer_table
    if kind == predict.TYPE:
        return predict.SPEC, predict_table
    if kind == evaluate.TYPE:
        return evaluate.SPEC, evaluate_table
    if kind == "dataset.Sklearn@1":
        with importing_sklearn():
            from .sklearn.definition import SPEC
            from .sklearn.execute import sklearn_dataset
        return SPEC, sklearn_dataset
    unknown_type(kind)
