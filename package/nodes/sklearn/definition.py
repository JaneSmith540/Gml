"""用当前环境的 sklearn.datasets 公开签名生成拼图，不调用数据源。"""

import json
from inspect import Parameter, signature

from sklearn import datasets

TYPE = "dataset.Sklearn@1"

# 文件接口、原始图像和超大型稀疏矩阵需要专用入口。
_EXCLUDED = {
    "load_files",
    "load_svmlight_file",
    "load_svmlight_files",
    "fetch_file",
    "load_sample_image",
    "load_sample_images",
    "fetch_species_distributions",
    "fetch_rcv1",
    "fetch_20newsgroups_vectorized",
}
_HIDDEN = {"data_home", "read_csv_kwargs", "slice_"}

_LABELS = {
    "load_iris": "鸢尾花",
    "load_wine": "葡萄酒",
    "load_breast_cancer": "乳腺癌",
    "load_digits": "手写数字",
    "load_diabetes": "糖尿病",
    "load_linnerud": "体能测试",
    "make_biclusters": "双向聚类矩阵",
    "make_blobs": "多簇样本",
    "make_checkerboard": "棋盘分块矩阵",
    "make_circles": "同心圆",
    "make_classification": "分类样本",
    "make_friedman1": "Friedman 回归 1",
    "make_friedman2": "Friedman 回归 2",
    "make_friedman3": "Friedman 回归 3",
    "make_gaussian_quantiles": "高斯分位数分类",
    "make_hastie_10_2": "Hastie 二分类",
    "make_low_rank_matrix": "低秩矩阵",
    "make_moons": "双月形样本",
    "make_multilabel_classification": "多标签分类",
    "make_regression": "回归样本",
    "make_s_curve": "S 形曲面",
    "make_sparse_coded_signal": "稀疏编码信号",
    "make_sparse_spd_matrix": "稀疏正定矩阵",
    "make_sparse_uncorrelated": "稀疏无关特征回归",
    "make_spd_matrix": "正定矩阵",
    "make_swiss_roll": "瑞士卷",
    "fetch_california_housing": "加州房价",
    "fetch_openml": "OpenML",
    "fetch_covtype": "森林覆盖类型",
    "fetch_kddcup99": "KDD Cup 99",
    "fetch_lfw_people": "LFW 人脸",
    "fetch_lfw_pairs": "LFW 人脸对",
    "fetch_olivetti_faces": "Olivetti 人脸",
    "fetch_20newsgroups": "新闻组文本",
}


def discover(module):
    """只收录可通过 JSON 命名参数调用的公开函数。"""
    functions = {}
    for name in sorted(module.__all__):
        if name in _EXCLUDED or not name.startswith(("load_", "make_", "fetch_")):
            continue
        function = getattr(module, name)
        if not callable(function):
            continue
        params = signature(function).parameters.values()
        if all(
            p.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}
            and not (p.name in _HIDDEN and p.default is Parameter.empty)
            for p in params
        ):
            functions[name] = function
    return functions


def _describe(name, function):
    sig = signature(function)
    sig = sig.replace(
        parameters=[p for p in sig.parameters.values() if p.name not in _HIDDEN]
    )
    fields = []
    for p in sig.parameters.values():
        required = p.default is Parameter.empty
        field = {
            "name": p.name,
            "required": required,
            "display": "必填" if required else repr(p.default),
        }
        if not required:
            try:
                field["default"] = json.loads(json.dumps(p.default, allow_nan=False))
            except (TypeError, ValueError):
                pass
        fields.append(field)
    group = name.split("_")[0]
    return {
        "label": _LABELS.get(name, name),
        "group": group,
        "signature": name + str(sig),
        "parameters": fields,
        "hint": {
            "load": "读取 sklearn 自带的数据。",
            "make": "填写 random_state 可复现同一组样本。",
            "fetch": "运行时按需获取数据，可能需要联网。",
        }[group],
    }


DATASETS = discover(datasets)
FUNCTIONS = {name: _describe(name, f) for name, f in DATASETS.items()}
SPEC = {
    "label": "sklearn 内置数据集",
    "description": "调用当前环境的 sklearn.datasets 函数，读取、生成或按需获取数据。",
    "category": "数据来源",
    "inputs": {},
    "output": "Frame",
    "outputLabel": "数据表",
    "nextHint": "先查看列名和样本，再选择用于训练的目标列。",
    "params": {
        "dataset": {
            "label": "数据集函数",
            "kind": "choice",
            "default": "load_iris",
            "options": list(DATASETS),
            "optionLabels": {k: f"{v['label']} · {k}" for k, v in FUNCTIONS.items()},
            "functions": FUNCTIONS,
        },
        "kwargs": {"label": "函数参数", "kind": "kwargs", "default": {}},
    },
}
