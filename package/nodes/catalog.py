"""只从内置拼图中按版本取出执行入口。工作流不能指定 Python 路径。"""

from functools import partial

from .file import definition as local
from .file.execute import read_table
from .first_rows import definition as sample
from .first_rows.execute import first_rows


def bind(kind: str, directory=None):
    """按需加载可选依赖。文件目录由运行方绑定，不属于拼图参数。"""
    if kind == local.TYPE:
        return local.SPEC, partial(read_table, directory=directory)
    if kind == sample.TYPE:
        return sample.SPEC, first_rows
    if kind == "dataset.Sklearn@1":
        try:
            from .sklearn.definition import SPEC
            from .sklearn.execute import sklearn_dataset
        except ModuleNotFoundError as exc:
            raise ValueError(
                '需要安装 sklearn 数据集依赖，请运行 python -m pip install -e ".[sklearn]"'
            ) from exc
        return SPEC, sklearn_dataset
    raise ValueError(f"尚未注册类型 {kind}，请检查拼图类型和版本")
