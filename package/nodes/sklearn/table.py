"""把 sklearn.datasets 的返回值转成一行一个样本的 Polars 表。"""

from collections.abc import Mapping
from itertools import islice

import numpy as np
import polars as pl
from scipy.sparse import issparse
from sklearn.preprocessing import MultiLabelBinarizer


def _matrix_only(x, second, third):
    """识别行列掩码或稀疏编码字典。它们不代表逐行的预测目标。"""
    if not all(isinstance(v, np.ndarray) and v.ndim == 2 for v in (x, second, third)):
        return False
    rows, columns = x.shape
    count = second.shape[0]
    if second.dtype == third.dtype == np.bool_:
        return second.shape == (count, rows) and third.shape == (count, columns)
    if second.shape != (count, columns) or third.shape != (rows, count):
        return False
    # 方阵可能与 make_regression(coef=True) 同形。字典行向量长度为 1，编码可还原原矩阵。
    if rows == count == columns:
        return (
            rows > 0
            and np.isclose(np.linalg.norm(second[0]), 1)
            and np.allclose(third[:3] @ second[:, :3], x[:3, :3])
        )
    return True


def _parts(value):
    if isinstance(value, Mapping):
        x = value.get("data", value.get("X"))
        if x is None:
            raise ValueError("数据包没有 data 或 X 表格，请选择返回逐行样本的函数。")
        return (
            x,
            value.get("target", value.get("y")),
            value.get("feature_names"),
            value.get("target_names"),
        )
    if isinstance(value, map):
        # sklearn 1.8 的 make_sparse_coded_signal 返回 map(np.squeeze, ...)。
        parts = list(islice(value, 4))
        if len(parts) != 3 or not all(isinstance(v, np.ndarray) for v in parts):
            raise ValueError("无法识别这组返回值，请提供一张表或 (X, y)。")
        x, dictionary, code = parts
        if x.ndim == 0 or (x.ndim == 1 and dictionary.ndim > code.ndim):
            x = x.reshape(1, -1)
        return x, None, None, None
    if isinstance(value, tuple):
        if value and all(np.isscalar(item) for item in value):
            return value, None, None, None
        if len(value) < 2:
            raise ValueError("数据元组缺少输入或目标，请提供 (X, y)。")
        x, y = value[:2]
        if len(value) == 3 and _matrix_only(x, y, value[2]):
            y = None
        return x, y, None, None
    return value, None, None, None


def _guard_sparse(shape, itemsize):
    if len(shape) != 2:
        raise ValueError("稀疏输入应为二维矩阵。")
    rows, columns = map(int, shape)
    cells = rows * columns
    if columns > 2048 or cells > 20_000_000 or cells * itemsize > 128 * 1024**2:
        raise ValueError(
            f"稀疏矩阵有 {rows:,} 行、{columns:,} 列，展开后过大。"
            "请先减少样本或特征，或在 Python 中直接使用稀疏矩阵。"
        )


def _columns(value):
    """返回行数、列数、可选原列名和逐列迭代器，不把整张混合类型表转成字符串。"""
    if isinstance(value, pl.Series):
        value = value.to_frame()
    if isinstance(value, pl.DataFrame):
        return *value.shape, value.columns, value.iter_columns()
    if issparse(value):
        _guard_sparse(value.shape, value.dtype.itemsize)
        value = value.toarray()
    if type(value).__module__.startswith("pandas."):
        import pandas as pd

        if isinstance(value, pd.Series):
            value = (
                value.to_frame()
                if value.name is not None
                else value.to_frame("feature_0")
            )
        if not isinstance(value, pd.DataFrame):
            raise ValueError("请提供 pandas 的 DataFrame 或 Series。")
        if any(isinstance(t, pd.SparseDtype) for t in value.dtypes):
            _guard_sparse(value.shape, 8)

        def columns():
            # 按位置读取，保留重名列。扩展类型的 pd.NA 转成空值，无需安装 PyArrow。
            for i, dtype in enumerate(value.dtypes):
                s = value.iloc[:, i]
                if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                    yield s.to_numpy(dtype=object, na_value=None)
                else:
                    yield s.to_numpy()

        return *value.shape, list(value.columns), columns()
    if isinstance(value, (list, tuple)):
        value = np.asarray(value, dtype=object)
    if not isinstance(value, np.ndarray) or value.ndim not in (1, 2):
        raise ValueError(
            "只支持一维样本或二维表格。图像、张量等数据请先按样本提取特征。"
        )
    if value.dtype.kind in "cV":
        raise ValueError("请先把复数或结构化字段拆成普通数值列。")
    if value.ndim == 1:
        value = value.reshape(-1, 1)
    return *value.shape, None, (value[:, i] for i in range(value.shape[1]))


def _series(values):
    if isinstance(values, pl.Series):
        column = values
    else:
        if values.dtype.kind in "OS":
            # KDD Cup 的离散字段和标签可能是字节串。
            values = [
                v.decode("utf-8") if isinstance(v, bytes) else v
                for v in values.tolist()
            ]
        column = pl.Series(values, strict=False, nan_to_null=True)
    if column.dtype.is_nested() or column.dtype == pl.Object:
        raise ValueError("表格中含有嵌套数据，请先把每个字段整理成一个数值或一段文本。")
    return column


def _named(value, names, used, *, target=False, height=None):
    rows, width, original, columns = _columns(value)
    if not rows or not width:
        raise ValueError("数据为空，请增加样本或特征。")
    if height is not None and rows != height:
        raise ValueError(
            f"输入有 {height} 行，目标有 {rows} 行。请提供每行对应一个样本的目标。"
        )
    if names is None or isinstance(names, str) or len(names) != width:
        names = original
    result = []
    for i, values in enumerate(columns):
        col = _series(values)
        if target and i == 0:
            result.append(col.alias("target"))
            continue
        name = names[i] if names is not None else None
        default = f"target_{i}" if target else f"feature_{i}"
        if not target and width == 1 and col.dtype == pl.String:
            default = "text"
        base = default if name is None or not str(name).strip() else str(name)
        key, suffix = base, 1
        while key in used:
            suffix += 1
            key = f"{base} ({suffix})"
        used.add(key)
        result.append(col.alias(key))
    return result


def as_table(value) -> pl.DataFrame:
    """保留样本顺序和所有目标列。首个目标命名为 target，纯输入保留原有列。"""
    try:
        x, y, features, targets = _parts(value)
        used = {"target"} if y is not None else set()
        columns = _named(x, features, used)
        if y is not None:
            # make_regression 只有一个样本时，会把目标压缩成标量或一维数组。
            if len(columns[0]) == 1 and isinstance(y, np.ndarray) and y.ndim < 2:
                y = y.reshape(1, -1)
            # return_indicator=False 返回每个样本拥有的标签列表，不是定宽目标矩阵。
            if isinstance(y, list) and y and isinstance(y[0], (list, tuple, set)):
                if (
                    len({len(row) for row in y}) != 1
                    or isinstance(y[0], set)
                    or any(isinstance(label, np.integer) for label in y[0])
                ):
                    encoder = MultiLabelBinarizer(sparse_output=True)
                    y = encoder.fit_transform(y)
                    if targets is None:
                        targets = [f"target_{label}" for label in encoder.classes_]
            columns.extend(
                _named(y, targets, used, target=True, height=len(columns[0]))
            )
        return pl.DataFrame(columns)
    except UnicodeError as exc:
        raise ValueError("字节列无法按 UTF-8 解码，请先把文本转换为 UTF-8。") from exc
    except (TypeError, OverflowError, pl.exceptions.PolarsError) as exc:
        raise ValueError(
            "无法转换为表格。请检查每行的列数和每列的数据类型是否一致。"
        ) from exc
