"""「训练模型」接收一张表或一份已处理的特征。"""

TYPE = "table.Fit@1"
SPEC = {
    "label": "训练模型",
    "description": "选择要预测的列，用一份表格或已处理的特征训练分类或回归模型。",
    "category": "训练与预测",
    "inputs": {"data": "Frame"},
    "inputLabel": "训练数据",
    "accepts": {"data": ["Frame", "Prepared"]},
    "output": "Fitted",
    "outputLabel": "训练好的模型",
    "outputs": {"fitted": "Fitted", "predictions": "Frame"},
    "defaultOutput": "fitted",
    "outputLabels": {"fitted": "训练好的模型", "predictions": "预测表"},
    "params": {
        "target": {
            "kind": "column",
            "label": "目标列",
            "default": "",
            "help": "留空时沿用上游选择的目标列，或使用名为 target 的列。",
        },
        "exclude": {
            "kind": "text",
            "label": "忽略的列",
            "default": "",
            "help": "输入原表时填写。已接入处理后的特征时，在「处理特征」中选列。",
        },
        "task": {
            "kind": "choice",
            "label": "预测任务",
            "default": "auto",
            "options": ["auto", "classification", "regression"],
            "optionLabels": {
                "auto": "自动判断",
                "classification": "分类",
                "regression": "回归",
            },
        },
        "algorithm": {
            "kind": "choice",
            "label": "算法",
            "default": "linear",
            "options": ["linear", "tree", "forest"],
            "optionLabels": {
                "linear": "线性模型",
                "tree": "决策树",
                "forest": "随机森林",
            },
            "help": "线性模型在分类任务中使用逻辑回归，在回归任务中使用线性回归。",
        },
        "max_depth": {"kind": "int", "label": "树的最大深度", "default": 6, "min": 1},
        "seed": {
            "kind": "int",
            "label": "随机种子",
            "default": 42,
            "min": 0,
            "max": 2**32 - 1,
        },
        "oof_folds": {
            "kind": "int",
            "label": "单表预测折数",
            "default": 5,
            "min": 2,
            "max": 1000,
            "help": "没有单独的验证表时，读取预测表会在当前训练表内做折外预测。已有验证表时沿用原划分。",
        },
        "kwargs": {
            "kind": "kwargs",
            "label": "额外模型参数",
            "default": None,
            "help": "使用 sklearn 参数名。同名参数以此处的值为准。",
        },
    },
    "cache": True,
}


_GROUPS = {
    "calibration": "概率校准",
    "compose": "目标变换",
    "cross_decomposition": "交叉分解",
    "discriminant_analysis": "判别分析",
    "dummy": "基准模型",
    "ensemble": "集成学习",
    "gaussian_process": "高斯过程",
    "kernel_ridge": "核方法",
    "linear_model": "线性模型",
    "naive_bayes": "朴素贝叶斯",
    "neighbors": "最近邻",
    "neural_network": "神经网络",
    "svm": "支持向量机",
    "tree": "决策树",
}

# 分类、回归和交叉验证版本共用中文名和搜索词。可用模型由 sklearn 扫描结果决定。
_NAMES = {
    "AdaBoost": ("自适应提升", []),
    "ARDRegression": ("自动相关性确定回归", ["ard"]),
    "Bagging": ("装袋法", []),
    "BayesianRidge": ("贝叶斯岭回归", []),
    "BernoulliNB": ("伯努利朴素贝叶斯", ["bnb"]),
    "Calibrated": ("概率校准", []),
    "DecisionTree": ("决策树", ["dt"]),
    "Dummy": ("基准", []),
    "ElasticNet": ("弹性网络", ["enet"]),
    "ExtraTree": ("极端随机树", []),
    "ExtraTrees": ("极端随机树集成", ["et", "极端随机森林"]),
    "GaussianNB": ("高斯朴素贝叶斯", ["gnb"]),
    "GaussianProcess": ("高斯过程", ["gp"]),
    "GradientBoosting": ("梯度提升树", ["gbdt", "gbm"]),
    "HistGradientBoosting": ("直方图梯度提升树", ["gbdt", "hgb"]),
    "Huber": ("胡贝尔", []),
    "KernelRidge": ("核岭回归", ["krr"]),
    "KNeighbors": ("K 近邻", ["knn", "k最近邻"]),
    "Lars": ("最小角回归", []),
    "Lasso": ("套索回归", []),
    "LassoLars": ("最小角套索回归", []),
    "LassoLarsIC": ("按信息准则选择的套索回归", []),
    "LinearDiscriminantAnalysis": ("线性判别分析", ["lda"]),
    "LinearRegression": ("线性回归", ["lr", "ols"]),
    "LinearSVC": ("线性支持向量分类", ["svm"]),
    "LinearSVR": ("线性支持向量回归", ["svm"]),
    "LogisticRegression": ("逻辑回归", ["lr", "logit"]),
    "MLP": ("多层感知机", ["mlp"]),
    "NearestCentroid": ("最近质心分类", []),
    "NuSVC": ("ν 支持向量分类", ["svm"]),
    "NuSVR": ("ν 支持向量回归", ["svm"]),
    "OrthogonalMatchingPursuit": ("正交匹配追踪", ["omp"]),
    "Perceptron": ("感知机", []),
    "PLSRegression": ("偏最小二乘回归", ["pls"]),
    "QuadraticDiscriminantAnalysis": ("二次判别分析", ["qda"]),
    "Quantile": ("分位数", []),
    "RandomForest": ("随机森林", ["rf"]),
    "RANSAC": ("随机采样一致性", []),
    "Ridge": ("岭回归", []),
    "RidgeClassifier": ("岭分类", []),
    "SGD": ("随机梯度下降", ["sgd"]),
    "SVC": ("支持向量分类", ["svm"]),
    "SVR": ("支持向量回归", ["svm"]),
    "TheilSen": ("泰尔森", []),
    "TransformedTarget": ("目标变换", []),
    "Tweedie": ("特威迪", []),
}


def _label(name):
    key = name.removesuffix("CV")
    suffix = ""
    if key not in _NAMES:
        for ending, label in (("Classifier", "分类"), ("Regressor", "回归")):
            if key.endswith(ending):
                key = key.removesuffix(ending)
                suffix = label
                break
    title, aliases = _NAMES.get(key, (key, []))
    return title + suffix + ("（交叉验证）" if name.endswith("CV") else ""), aliases


def with_estimators():
    """按需生成画布目录，保留按任务自动选型的三个原有选项。"""
    from package.shared.estimators import estimators
    from package.shared.training import ALIASES, LINEAR_ITERATIONS

    from .parameters import parameter_fields

    params = SPEC["params"]
    field = params["algorithm"]
    labels = field["optionLabels"].copy()
    models = {}
    for name, model in estimators().items():
        labels[name], aliases = _label(name)
        models[name] = {
            "task": model.task,
            "group": _GROUPS.get(model.cls.__module__.split(".")[1], "其他"),
            "aliases": aliases,
            "maxDepth": "max_depth" in model.parameters,
            "fields": parameter_fields(model.cls),
        }
    algorithm = {
        **field,
        "options": [*field["options"], *models],
        "optionLabels": labels,
        "estimators": models,
        "shortcuts": ALIASES,
        "linearIterations": LINEAR_ITERATIONS,
        "help": "「常用」中的算法随预测任务切换模型。支持概率预测的分类器会输出概率列。",
    }
    return {**SPEC, "params": {**params, "algorithm": algorithm}}
