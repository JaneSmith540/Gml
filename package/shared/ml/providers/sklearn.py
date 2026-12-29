"""按需发现表格、文本和图像任务的 sklearn 模型，提供画布搜索用的名称和类别。"""

from dataclasses import dataclass, replace
from functools import cache
from inspect import Parameter, signature

from ..._error import train as checks
from ..._error.node import importing_sklearn
from ..specs import ModelSpec
from ..tasks import normalize_quantiles
from .sklearn_composite import base_arguments, base_fields
from .sklearn_fields import parameter_fields

LINEAR_ITERATIONS = 1000

# 单目标最多提取一个典型成分。保序回归在训练范围外使用最近端点的值。
_DEFAULTS = {
    "CCA": {"n_components": 1},
    "PLSCanonical": {"n_components": 1},
    "IsotonicRegression": {"out_of_bounds": "clip"},
}


@dataclass
class _QuantileRegressors:
    """每个分位点使用一个独立模型，按用户填写的顺序输出各列。"""

    models: tuple

    @property
    def quantiles(self):
        return tuple(model.quantile for model in self.models)

    def fit(self, x, y):
        for model in self.models:
            model.fit(x, y)
        return self

    def predict(self, x):
        import numpy as np

        return np.column_stack([model.predict(x) for model in self.models])


class SklearnExecution:
    """把表格训练的公共选项转换成 sklearn 的构造参数。"""

    def fields(self, spec):
        fields = {**base_fields(spec.cls.__name__), **parameter_fields(spec.cls)}
        defaults = _DEFAULTS.get(spec.cls.__name__, {})
        return {
            key: {**value, "default": defaults.get(key, value["default"])}
            for key, value in fields.items()
            if key in spec.parameters
        }

    def create(self, spec, *, algorithm, seed, max_depth, kwargs):
        options = _DEFAULTS.get(spec.cls.__name__, {}).copy()
        if "random_state" in spec.parameters:
            options["random_state"] = seed
        if "max_depth" in spec.parameters:
            options["max_depth"] = max_depth
        if algorithm == "linear" and spec.task in ("classification", "multilabel"):
            options["max_iter"] = LINEAR_ITERATIONS
        checks.check_kwargs(spec, kwargs)
        kwargs = kwargs.copy()
        options.update(base_arguments(spec.cls.__name__, kwargs, seed=seed))
        model = spec.cls(**options)
        if spec.task == "quantile":
            levels = normalize_quantiles(kwargs.get("quantile", model.quantile))
            return _QuantileRegressors(
                tuple(spec.cls(**{**kwargs, "quantile": level}) for level in levels)
            )
        if "quantile" in spec.tasks:
            checks.check_single_quantile(kwargs.get("quantile"))
        model.set_params(**kwargs)
        if spec.task == "multilabel" and spec.cls.__name__ == "LogisticRegression":
            with importing_sklearn():
                from sklearn.multiclass import OneVsRestClassifier

            # 每列拟合一个二分类器，某一折只有一种取值时也能预测。
            return OneVsRestClassifier(model)
        return model

    def fit(self, model, x, y):
        features = x.to_numpy()
        checks.check_features("sklearn", model, features)
        checks.check_target_range(model, y)
        checks.check_dimensions(model, x, y)
        targets = y.to_numpy()
        if type(model).__name__ == "RadiusNeighborsRegressor":
            # sklearn 用目标列的类型预留 NaN，整数列也要转换为浮点数。
            targets = targets.astype(float, copy=False)
        return model.fit(features, targets)

    def refit(self, model, x, y):
        with importing_sklearn():
            from sklearn.base import clone

        if isinstance(model, _QuantileRegressors):
            fresh = _QuantileRegressors(tuple(clone(item) for item in model.models))
        else:
            fresh = clone(model)
        return self.fit(fresh, x, y)


def text_vectorizer(*, max_features=30000):
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        analyzer="char", ngram_range=(1, 2), max_features=max_features
    )


class _TextExecution(SklearnExecution):
    """每次拟合都从当前训练行学习词表，保存模型时一并保留词表。"""

    def create(self, spec, **options):
        with importing_sklearn():
            import numpy as np
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import FunctionTransformer

        return make_pipeline(
            FunctionTransformer(np.ravel),
            text_vectorizer(),
            super().create(spec, **options),
        )


def _pixel_features(rows):
    import numpy as np

    # 让每张图的向量长度不超过 1，保留亮度差异，同时避免像素数量压过文本特征。
    pixels = np.vstack(rows)
    return pixels / np.sqrt(pixels.shape[1])


class _ImageTextExecution(SklearnExecution):
    """按行合并像素和文本特征，交给同一个分类器或回归器拟合。"""

    def create(self, spec, **options):
        with importing_sklearn():
            from sklearn.compose import ColumnTransformer
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import FunctionTransformer

        features = ColumnTransformer(
            [
                ("image", FunctionTransformer(_pixel_features), 0),
                ("text", text_vectorizer(), 1),
            ],
            sparse_threshold=1.0,
        )
        return make_pipeline(features, super().create(spec, **options))


_EXECUTION = SklearnExecution()

# 已验证这些树模型能联合拟合多个标签，并按标签返回类别和概率。
_MULTILABEL_TREES = {
    "DecisionTreeClassifier",
    "ExtraTreeClassifier",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
}

# sklearn 1.8 已弃用。
_DEPRECATED = {"PassiveAggressiveClassifier", "PassiveAggressiveRegressor"}

_GROUPS = {
    "calibration": "概率校准",
    "compose": "目标变换",
    "cross_decomposition": "交叉分解",
    "discriminant_analysis": "判别分析",
    "dummy": "基准模型",
    "ensemble": "集成学习",
    "gaussian_process": "高斯过程",
    "isotonic": "保序回归",
    "semi_supervised": "半监督学习",
    "kernel_ridge": "核方法",
    "linear_model": "线性模型",
    "model_selection": "分类阈值",
    "multiclass": "多分类策略",
    "multioutput": "多输出模型",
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
    "CCA": ("典型相关分析", []),
    "CategoricalNB": ("类别朴素贝叶斯", ["分类朴素贝叶斯"]),
    "ClassifierChain": ("分类器链", ["多标签分类链"]),
    "ComplementNB": ("补集朴素贝叶斯", ["cnb"]),
    "DecisionTree": ("决策树", ["dt"]),
    "Dummy": ("基准", []),
    "ElasticNet": ("弹性网络", ["enet"]),
    "ExtraTree": ("极端随机树", []),
    "ExtraTrees": ("极端随机树集成", ["et", "极端随机森林"]),
    "FixedThreshold": ("固定阈值", []),
    "Gamma": ("伽马", []),
    "GaussianNB": ("高斯朴素贝叶斯", ["gnb"]),
    "GaussianProcess": ("高斯过程", ["gp"]),
    "GradientBoosting": ("梯度提升树", ["gbdt", "gbm"]),
    "HistGradientBoosting": ("直方图梯度提升树", ["gbdt", "hgb"]),
    "Huber": ("胡贝尔", []),
    "IsotonicRegression": ("保序回归", ["单调回归"]),
    "KernelRidge": ("核岭回归", ["krr"]),
    "KNeighbors": ("K 近邻", ["knn", "k最近邻"]),
    "LabelPropagation": ("标签传播", []),
    "LabelSpreading": ("标签扩散", []),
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
    "MultiOutputClassifier": ("逐标签分类", ["多输出分类"]),
    "MultiOutputRegressor": ("逐目标回归", ["多输出回归"]),
    "MultiTaskElasticNet": ("多任务弹性网络回归", ["多目标弹性网络"]),
    "MultiTaskLasso": ("多任务套索回归", ["多目标套索"]),
    "MultinomialNB": ("多项式朴素贝叶斯", ["mnb"]),
    "NearestCentroid": ("最近质心分类", []),
    "NuSVC": ("ν 支持向量分类", ["svm"]),
    "NuSVR": ("ν 支持向量回归", ["svm"]),
    "OneVsOne": ("一对一", ["ovo"]),
    "OneVsRest": ("一对其余", ["ovr", "一对多"]),
    "OutputCode": ("纠错输出码", ["ecoc"]),
    "OrthogonalMatchingPursuit": ("正交匹配追踪", ["omp"]),
    "Perceptron": ("感知机", []),
    "PLSCanonical": ("典型偏最小二乘回归", ["pls"]),
    "PLSRegression": ("偏最小二乘回归", ["pls"]),
    "Poisson": ("泊松", []),
    "QuadraticDiscriminantAnalysis": ("二次判别分析", ["qda"]),
    "Quantile": ("分位数", []),
    "RadiusNeighbors": ("半径近邻", ["半径邻居"]),
    "RandomForest": ("随机森林", ["rf"]),
    "RANSAC": ("随机采样一致性", []),
    "RegressorChain": ("回归器链", ["回归链"]),
    "Ridge": ("岭回归", []),
    "RidgeClassifier": ("岭分类", []),
    "SelfTraining": ("自训练", ["半监督"]),
    "SGD": ("随机梯度下降", ["sgd"]),
    "Stacking": ("堆叠", ["堆栈"]),
    "SVC": ("支持向量分类", ["svm"]),
    "SVR": ("支持向量回归", ["svm"]),
    "TheilSen": ("泰尔森", []),
    "TransformedTarget": ("目标变换", []),
    "TunedThreshold": ("调优阈值", ["阈值调优"]),
    "Voting": ("投票", []),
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


@cache
def estimators() -> dict[str, ModelSpec]:
    """每个进程只扫描一次。缓存类和参数名，每次训练单独创建模型。"""
    with importing_sklearn():
        from sklearn.utils import get_tags
        from sklearn.utils.discovery import all_estimators

    models = {}
    kinds = {"classifier": "classification", "regressor": "regression"}
    for name, cls in all_estimators(type_filter=list(kinds)):
        params = signature(cls).parameters
        if name in _DEPRECATED:
            continue
        bases = base_arguments(name, {})
        if any(
            p.default is Parameter.empty and key not in bases
            for key, p in params.items()
        ):
            continue
        tags = get_tags(cls(**bases))
        # 特征或目标有取值限制时，必须已有对应的运行检查。
        if (
            (tags.input_tags.two_d_array or name == "IsotonicRegression")
            and (tags.target_tags.single_output or tags.target_tags.multi_output)
            and (
                not tags.input_tags.positive_only or name in checks.FEATURE_REQUIREMENTS
            )
            and (
                not tags.target_tags.positive_only or name in checks.TARGET_REQUIREMENTS
            )
            and tags.estimator_type in kinds
            and callable(getattr(cls, "predict", None))
        ):
            task = kinds[tags.estimator_type]
            if not tags.target_tags.single_output:
                task = "multioutput" if task == "regression" else "multilabel"
            tasks = (task,)
            if task == "classification":
                multiclass = tags.classifier_tags and tags.classifier_tags.multi_class
                tasks = ("binary", "multiclass") if multiclass else ("binary",)
                if name in {"LogisticRegression", "OneVsRestClassifier"} or (
                    name in _MULTILABEL_TREES
                    and tags.classifier_tags
                    and tags.classifier_tags.multi_label
                    and tags.target_tags.multi_output
                ):
                    tasks += ("multilabel",)
            elif name == "QuantileRegressor":
                tasks = ("regression", "quantile")
            elif task == "regression" and tags.target_tags.multi_output:
                # 同一回归器可直接拟合多列数值目标，仍保留原有单目标入口。
                tasks = ("regression", "multioutput")
            label, aliases = _label(name)
            models[name] = ModelSpec(
                cls=cls,
                execution=_EXECUTION,
                task=task,
                parameters=(frozenset(params) - checks.UNSUPPORTED_ARGUMENTS)
                | frozenset(base_fields(name)),
                label=label,
                aliases=tuple(aliases),
                group=_GROUPS.get(cls.__module__.split(".")[1], "其他"),
                provider="sklearn",
                learning_mode="semi_supervised"
                if name in checks.SEMI_SUPERVISED
                else "supervised",
                modalities=("tabular",),
                tasks=tasks,
                requirement=checks.FEATURE_REQUIREMENTS.get(name)
                or checks.TARGET_REQUIREMENTS.get(name)
                or checks.DIMENSION_REQUIREMENTS.get(name, ""),
            )
    return models


@cache
def training_estimators() -> dict[str, ModelSpec]:
    """按模态登记模型，原有表格模型的输入要求不变。"""
    models = estimators().copy()
    models["TfidfLogisticRegression"] = replace(
        models["LogisticRegression"],
        execution=_TextExecution(),
        label="字符 TF-IDF + 逻辑回归",
        aliases=("tfidf", "文本分类"),
        group="文本分类",
        modalities=("text",),
        tasks=("binary", "multiclass"),
    )
    models["TfidfRidge"] = replace(
        models["Ridge"],
        execution=_TextExecution(),
        label="字符 TF-IDF + 岭回归",
        aliases=("tfidf", "文本回归"),
        group="文本回归",
        modalities=("text",),
        tasks=("regression",),
        # 文本特征是稀疏矩阵，让岭回归自动选择兼容的求解器。
        parameters=models["Ridge"].parameters - {"solver"},
    )
    models["PixelLogisticRegression"] = replace(
        models["LogisticRegression"],
        label="彩色像素 + 逻辑回归",
        aliases=("像素", "图片分类", "图像分类"),
        group="图像分类",
        modalities=("image",),
        tasks=("binary", "multiclass"),
    )
    models["PixelRidge"] = replace(
        models["Ridge"],
        label="彩色像素 + 岭回归",
        aliases=("像素", "图片回归", "图像回归"),
        group="图像回归",
        modalities=("image",),
        tasks=("regression",),
    )
    models["PixelTfidfLogisticRegression"] = replace(
        models["LogisticRegression"],
        execution=_ImageTextExecution(),
        label="彩色像素 + 字符 TF-IDF + 逻辑回归",
        aliases=("图文", "图文分类", "图文联合分类", "tfidf"),
        group="图文联合分类",
        modalities=("image", "text"),
        tasks=("binary", "multiclass"),
    )
    models["PixelTfidfRidge"] = replace(
        models["TfidfRidge"],
        execution=_ImageTextExecution(),
        label="彩色像素 + 字符 TF-IDF + 岭回归",
        aliases=("图文", "图文回归", "图文联合回归", "tfidf"),
        group="图文联合回归",
        modalities=("image", "text"),
        tasks=("regression",),
    )
    return models
