"""表格中的类别、文本和图片只从列值读取。"""

import polars as pl

from package.shared._error import operation as checks, prepare
from package.shared._error.parameters import check_integer
from package.shared.preprocessing import _ImageStep

from .estimators import construct
from .features import feature_table

_TEXT = {"CountVectorizer", "TfidfVectorizer", "HashingVectorizer"}
_LABELS = {"LabelEncoder", "LabelBinarizer", "MultiLabelBinarizer"}
_ENCODERS = {"OneHotEncoder", "OrdinalEncoder", "TargetEncoder"}
ENCODING = (
    _TEXT | _LABELS | _ENCODERS | {"PatchExtractor", "DictVectorizer", "FeatureHasher"}
)


def _patches(data, target, name, model):
    import numpy as np

    size = model.patch_size
    checks.require(
        isinstance(size, list) and len(size) == 2,
        "图块大小请填写 [高, 宽]。",
        "kwargs.patch_size",
    )
    for side in size:
        check_integer("kwargs.patch_size", side, "图块边长", 1, 16)
    h, w = model.patch_size = tuple(size)
    check_integer(
        "kwargs.max_patches",
        model.max_patches,
        "每张图的图块数",
        1,
        (17 - h) * (17 - w),
    )
    count = model.max_patches
    prepare.check_size(h * w * 3 + 3, data.height * count, port="data")
    checks.require(
        target not in {"原行号", "图块编号"},
        "目标列名与结果列名重复，请先修改列名。",
        "target",
    )
    images = _ImageStep(name).pixels(data, "data").reshape(-1, 16, 16, 3)
    blocks = model.fit_transform(images).reshape(data.height * count, -1)
    ids = (
        data.row_ids.to_numpy()
        if hasattr(data, "row_ids")
        else np.arange(1, data.height + 1)
    )
    source = pl.DataFrame(
        {
            "原行号": np.repeat(ids, count),
            "图块编号": np.tile(np.arange(1, count + 1), data.height),
        }
    )
    if target:
        source = source.with_columns(
            data[target].gather(np.repeat(np.arange(data.height), count))
        )
    result = feature_table(source, target, blocks, prefix="像素")
    return result.insert_column(0, source["图块编号"]).insert_column(
        0, source["原行号"]
    )


def _labels(data, name, method, model):
    x = data[name]
    if method == "LabelEncoder":
        return model.fit_transform(x.to_numpy()), [name]
    if method == "MultiLabelBinarizer":
        prepare.check_text(data, name, "data")
        x = [
            [s.strip() for s in value.replace("，", ",").split(",") if s.strip()]
            for value in x
        ]
    else:
        x = x.to_numpy()
    # 避免高基数标签在检查输出大小前转成稠密矩阵。
    checks.require(
        model.sparse_output,
        "请保留稀疏输出，展开前需要检查特征数。",
        "kwargs.sparse_output",
    )
    values = model.fit_transform(x)
    labels = model.classes_[-values.shape[1] :]
    return values, [f"{name}_{value}" for value in labels]


def _text(data, name, model, params):
    prepare.check_text(data, name, "data")
    checks.require(
        "token_pattern" not in params,
        "文本向量化不接收自定义正则表达式。",
        "kwargs.token_pattern",
    )
    start, end = model.ngram_range
    check_integer("kwargs.ngram_range", end, "最大片段长度", 1, 10)
    check_integer("kwargs.ngram_range", start, "最小片段长度", 1, end)
    prepare.check_size(end - start + 1, data[name].str.len_chars().sum(), port="data")
    return model.fit_transform(data[name].to_list())


def encode(data, target, names, method, params):
    if method in _TEXT | _LABELS | {"PatchExtractor"}:
        checks.input_table(
            len(names) == 1, "请用「忽略的列」或「选择列」只保留一列输入。"
        )
    model = construct(method, params)
    name = names[0]
    if method == "PatchExtractor":
        return _patches(data, target, name, model)
    prepare.check_frame(data, names, "data")
    if any(data[n].null_count() for n in names):
        checks.require_complete(data[names], method, "算法处理")
    if hasattr(model, "n_features"):
        check_integer("kwargs.n_features", model.n_features, "特征数", 1, 10000)
    if method in _LABELS:
        values, columns = _labels(data, name, method, model)
    elif method in _ENCODERS:
        x = data.select(names).to_numpy()
        if method == "TargetEncoder":
            from sklearn.utils.multiclass import type_of_target

            y = data[target].to_numpy()
            kind = (
                type_of_target(y) if model.target_type == "auto" else model.target_type
            )
            if kind == "multiclass":
                prepare.check_size(
                    len(names) * data[target].n_unique(), data.height, port="data"
                )
            values = model.fit_transform(x, y)
        else:
            if method == "OneHotEncoder":
                checks.require(
                    model.sparse_output,
                    "请保留稀疏输出，展开前需要检查特征数。",
                    "kwargs.sparse_output",
                )
            values = model.fit_transform(x)
        columns = model.get_feature_names_out(names)
    else:
        if method in _TEXT:
            values = _text(data, name, model, params)
        else:
            if method == "DictVectorizer":
                checks.require(
                    model.sparse,
                    "请保留稀疏输出，展开前需要检查特征数。",
                    "kwargs.sparse",
                )
            else:
                checks.require(
                    model.input_type == "dict",
                    "特征哈希只接受字典输入。",
                    "kwargs.input_type",
                )
            values = model.fit_transform(data.select(names).iter_rows(named=True))
        columns = (
            model.get_feature_names_out()
            if hasattr(model, "get_feature_names_out")
            else None
        )
    return feature_table(data, target, values, columns, prefix=method)
