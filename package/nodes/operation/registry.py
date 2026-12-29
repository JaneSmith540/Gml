"""可执行算法、输入限制和结果含义。打开编辑器时无需加载 sklearn。"""

TASKS = {
    "clustering": "聚类",
    "reduction": "降维",
    "anomaly_detection": "异常检测",
    "preprocessing": "特征转换",
    "selection": "特征选择",
    "density_estimation": "密度估计",
    "neighbors": "近邻搜索",
    "covariance": "协方差估计",
    "composition": "组合与搜索",
}
OPERATIONS = {}


def _add(task, inputs, outputs, choices, *, target=False):
    for name, (label, defaults) in choices.items():
        OPERATIONS[name] = {
            "task": task,
            "label": f"{label}（{name}）",
            "inputs": inputs,
            "outputs": outputs,
            "defaults": defaults,
            "target": target,
        }


_add(
    "clustering",
    "数值列。簇数不能超过样本数，密度聚类还需足够的邻居。",
    "原表追加「簇编号」。密度聚类用负数表示噪声等未分组样本。",
    {
        "KMeans": ("K 均值", {"n_clusters": 2}),
        "MiniBatchKMeans": ("小批量 K 均值", {"n_clusters": 2}),
        "BisectingKMeans": ("二分 K 均值", {"n_clusters": 2}),
        "AffinityPropagation": ("近邻传播聚类", {}),
        "AgglomerativeClustering": ("凝聚聚类", {"n_clusters": 2}),
        "Birch": ("平衡迭代聚类", {"n_clusters": 2}),
        "DBSCAN": ("基于密度的聚类", {"eps": 0.5, "min_samples": 5}),
        "HDBSCAN": ("分层密度聚类", {"min_cluster_size": 5, "copy": True}),
        "MeanShift": ("均值漂移", {}),
        "OPTICS": ("密度可达性聚类", {"min_samples": 5}),
        "SpectralClustering": ("谱聚类", {"n_clusters": 2}),
    },
)
_add(
    "clustering",
    "正数矩阵，至少三行、三列。行和列都参与分组。",
    "按维度列出每行和每列的簇编号。",
    {
        "SpectralBiclustering": (
            "谱双聚类",
            {"n_clusters": 2, "n_components": 2, "n_best": 2},
        ),
        "SpectralCoclustering": ("谱共聚类", {"n_clusters": 2}),
    },
)
_add(
    "anomaly_detection",
    "数值列。椭圆包络适合样本数明显多于列数的表。局部离群因子按当前样本检测异常。",
    "原表追加「是否异常」和「异常分数」，分数越高越异常。",
    {
        "IsolationForest": ("孤立森林", {}),
        "OneClassSVM": ("单类支持向量机", {}),
        "SGDOneClassSVM": ("随机梯度单类支持向量机", {}),
        "LocalOutlierFactor": ("局部离群因子", {"n_neighbors": 5}),
        "EllipticEnvelope": ("椭圆包络", {}),
    },
)
_add(
    "density_estimation",
    "数值列。混合模型的成分数不能超过样本数。",
    "原表追加「对数密度」。混合模型还会追加「成分编号」。",
    {
        "KernelDensity": ("核密度估计", {"bandwidth": 1.0}),
        "GaussianMixture": ("高斯混合", {"n_components": 2}),
        "BayesianGaussianMixture": ("贝叶斯高斯混合", {"n_components": 2}),
    },
)
_add(
    "neighbors",
    "数值列。近邻数应小于样本数，半径按输入特征的尺度填写。",
    "每行表示一条有向邻接关系，排除自己。行号沿用原表，从 1 开始。",
    {
        "NearestNeighbors": ("近邻查询", {"n_neighbors": 3}),
        "KNeighborsTransformer": ("近邻图", {"n_neighbors": 3, "mode": "distance"}),
        "RadiusNeighborsTransformer": (
            "半径邻接图",
            {"radius": 1.0, "mode": "distance"},
        ),
    },
)
_add(
    "covariance",
    "数值列，每行一个观测。交叉验证需要足够的样本，图模型应避免常数列。",
    "协方差矩阵，首列标明每行对应的特征。",
    {
        "EmpiricalCovariance": ("经验协方差", {}),
        "ShrunkCovariance": ("收缩协方差", {"shrinkage": 0.1}),
        "LedoitWolf": ("Ledoit-Wolf 收缩", {}),
        "OAS": ("近似最优收缩", {}),
        "MinCovDet": ("最小协方差行列式", {}),
        "GraphicalLasso": ("稀疏逆协方差", {"alpha": 0.1}),
        "GraphicalLassoCV": ("交叉验证稀疏逆协方差", {"cv": 3}),
    },
)

_COMPONENTS = "输出嵌入或分解得到的特征列。原有目标列随表保留。"
_add(
    "reduction",
    "数值列。通常 n_components 不超过样本数和特征数的较小值。",
    _COMPONENTS,
    {
        "PCA": ("主成分分析", {"n_components": 2}),
        "IncrementalPCA": ("增量主成分分析", {"n_components": 2}),
        "KernelPCA": ("核主成分分析", {"n_components": 2, "kernel": "rbf"}),
        "SparsePCA": ("稀疏主成分分析", {"n_components": 2}),
        "MiniBatchSparsePCA": ("小批量稀疏主成分分析", {"n_components": 2}),
        "TruncatedSVD": ("截断奇异值分解", {"n_components": 2}),
        "FastICA": ("独立成分分析", {"n_components": 2}),
        "FactorAnalysis": ("因子分析", {"n_components": 2}),
        "DictionaryLearning": ("字典学习", {"n_components": 2}),
        "MiniBatchDictionaryLearning": ("小批量字典学习", {"n_components": 2}),
        "GaussianRandomProjection": ("高斯随机投影", {"n_components": 2}),
        "SparseRandomProjection": ("稀疏随机投影", {"n_components": 2}),
        "FeatureAgglomeration": ("特征聚类合并", {"n_clusters": 2}),
    },
)
_add(
    "reduction",
    "非负数值列。主题模型适合词频矩阵。",
    _COMPONENTS,
    {
        "NMF": ("非负矩阵分解", {"n_components": 2, "max_iter": 500}),
        "MiniBatchNMF": ("小批量非负矩阵分解", {"n_components": 2, "max_iter": 500}),
        "LatentDirichletAllocation": ("隐含狄利克雷分布主题模型", {"n_components": 2}),
    },
)
_add(
    "reduction",
    "数值列。dictionary 每行为一个字典原子，列数与特征数相同。默认取单位矩阵。",
    "以字典的各个原子为列，输出稀疏编码系数及原有目标列。",
    {"SparseCoder": ("稀疏编码", {"dictionary": "identity"})},
)
_add(
    "reduction",
    "数值列。近邻数和困惑度须小于样本数，局部线性嵌入还需要足够的邻居。",
    _COMPONENTS,
    {
        "ClassicalMDS": ("经典多维尺度分析", {"n_components": 2}),
        "MDS": (
            "多维尺度分析",
            {"n_components": 2, "init": "classical_mds", "n_init": 1},
        ),
        "TSNE": ("t 分布随机邻域嵌入", {"n_components": 2, "perplexity": 5}),
        "Isomap": ("等距映射", {"n_components": 2, "n_neighbors": 5}),
        "LocallyLinearEmbedding": (
            "局部线性嵌入",
            {"n_components": 2, "n_neighbors": 5},
        ),
        "SpectralEmbedding": ("谱嵌入", {"n_components": 2, "n_neighbors": 5}),
    },
)
_add(
    "reduction",
    "数值列和一个数值目标列。单目标时只支持一个成分。",
    _COMPONENTS,
    {"PLSSVD": ("偏最小二乘奇异值分解", {"n_components": 1})},
    target=True,
)
_add(
    "reduction",
    "数值列和一个分类目标列。输出维数不能超过特征数。",
    _COMPONENTS,
    {"NeighborhoodComponentsAnalysis": ("邻域成分分析", {"n_components": 2})},
    target=True,
)

_SELECTED = "保留入选的特征和原有目标列。"
_add(
    "selection",
    "数值列，至少一列的方差大于阈值。",
    _SELECTED,
    {"VarianceThreshold": ("按方差筛选", {"threshold": 0.0})},
)
_add(
    "selection",
    "数值列和一个目标列。score_func 可选 f_classif（分类）、f_regression（回归）或 chi2（非负特征分类）。",
    _SELECTED,
    {
        "SelectKBest": ("选择得分最高的特征", {"score_func": "f_classif", "k": 1}),
        "SelectPercentile": (
            "按百分比选择特征",
            {"score_func": "f_classif", "percentile": 50},
        ),
        "GenericUnivariateSelect": (
            "单变量筛选",
            {"score_func": "f_classif", "mode": "k_best", "param": 1},
        ),
        "SelectFdr": ("控制错误发现率", {"score_func": "f_classif", "alpha": 0.05}),
        "SelectFpr": ("控制假阳性率", {"score_func": "f_classif", "alpha": 0.05}),
        "SelectFwe": ("控制家族错误率", {"score_func": "f_classif", "alpha": 0.05}),
    },
    target=True,
)
_add(
    "selection",
    "数值列和一个目标列。estimator 可选 LogisticRegression（分类）或 Ridge（回归），通过 estimator_params 设置模型参数。",
    _SELECTED,
    {
        "SelectFromModel": (
            "按模型重要性选择特征",
            {"estimator": "LogisticRegression"},
        ),
        "RFE": ("递归消除特征", {"estimator": "LogisticRegression"}),
        "RFECV": ("交叉验证递归消除特征", {"estimator": "LogisticRegression", "cv": 3}),
        "SequentialFeatureSelector": (
            "顺序选择特征",
            {"estimator": "LogisticRegression", "cv": 3},
        ),
    },
    target=True,
)

_TRANSFORMED = "输出转换后的特征和原有目标列。"
_add(
    "preprocessing",
    "数值列。幂变换的 box-cox 方法要求输入为正数。",
    _TRANSFORMED,
    {
        "StandardScaler": ("标准化", {"with_mean": True, "with_std": True}),
        "MinMaxScaler": ("最大最小值缩放", {"feature_range": [0, 1]}),
        "MaxAbsScaler": ("按最大绝对值缩放", {}),
        "RobustScaler": ("按分位数缩放", {"quantile_range": [25, 75]}),
        "Normalizer": ("按行归一化", {"norm": "l2"}),
        "Binarizer": ("阈值二值化", {"threshold": 0.0}),
        "QuantileTransformer": ("分位数变换", {"n_quantiles": 10}),
        "PowerTransformer": ("幂变换", {"method": "yeo-johnson"}),
    },
)
_add(
    "preprocessing",
    "数值列，可以含空值。整列为空时请检查保留空列的设置。",
    _TRANSFORMED,
    {
        "SimpleImputer": ("单变量填补", {"strategy": "mean"}),
        "KNNImputer": ("近邻填补", {"n_neighbors": 5}),
        "MissingIndicator": ("标记缺失值", {"features": "all"}),
    },
)
_add(
    "preprocessing",
    "数值列。func 可选 log1p、sqrt、square 或 abs。对数和平方根需注意输入范围。",
    _TRANSFORMED,
    {"FunctionTransformer": ("逐元素函数变换", {"func": "log1p"})},
)
_add(
    "preprocessing",
    "数值列。最多输出 1 万列，多项式和样条次数不超过 20。",
    _TRANSFORMED,
    {
        "PolynomialFeatures": ("多项式特征", {"degree": 2}),
        "SplineTransformer": ("样条特征", {"n_knots": 5, "degree": 3}),
        "KBinsDiscretizer": (
            "连续特征分箱",
            {"n_bins": 5, "quantile_method": "averaged_inverted_cdf"},
        ),
        "RandomTreesEmbedding": ("随机树嵌入", {"n_estimators": 10, "max_depth": 3}),
    },
)
_add(
    "preprocessing",
    "数值列。按行内积构造线性核矩阵。",
    "输出中心化核矩阵，每列对应一个输入样本。原有目标列随表保留。",
    {"KernelCenterer": ("核矩阵中心化", {})},
)
_add(
    "preprocessing",
    "数值列。核近似的输出宽度由 n_components 控制。",
    _TRANSFORMED,
    {
        "RBFSampler": ("径向基核近似", {"n_components": 16}),
        "Nystroem": ("奈斯特罗姆核近似", {"n_components": 8}),
        "PolynomialCountSketch": ("多项式核近似", {"n_components": 16, "degree": 2}),
    },
)
_add(
    "preprocessing",
    "非负数值列。词频加权适合文档词频矩阵。",
    _TRANSFORMED,
    {
        "AdditiveChi2Sampler": ("加性卡方核近似", {"sample_steps": 2}),
        "SkewedChi2Sampler": ("偏斜卡方核近似", {"n_components": 16}),
        "TfidfTransformer": ("词频与逆文档频率加权", {}),
    },
)
_add(
    "preprocessing",
    "0 至 1 之间的数值列，每个数表示该特征取 1 的概率。",
    _TRANSFORMED,
    {"BernoulliRBM": ("伯努利受限玻尔兹曼机", {"n_components": 8})},
)

_add(
    "preprocessing",
    "数字或文本类别列。独热编码先保留稀疏结果，展开前检查列数。",
    _TRANSFORMED,
    {
        "OneHotEncoder": ("独热编码", {"handle_unknown": "ignore"}),
        "OrdinalEncoder": ("序数编码", {}),
    },
)
_add(
    "preprocessing",
    "数字或文本类别列和一个目标列。按折计算目标编码，分类时各类别应有足够样本。",
    _TRANSFORMED,
    {"TargetEncoder": ("目标编码", {"cv": 3})},
    target=True,
)
_add(
    "preprocessing",
    "保留一列待编码的数字或文本标签。不要把这一列设为目标列。",
    _TRANSFORMED,
    {
        "LabelEncoder": ("单列标签编码", {}),
        "LabelBinarizer": ("单列标签二值化", {"sparse_output": True}),
    },
)
_add(
    "preprocessing",
    "保留一列文本。每行的多个标签用逗号分隔。",
    _TRANSFORMED,
    {"MultiLabelBinarizer": ("多标签二值化", {"sparse_output": True})},
)
_add(
    "preprocessing",
    "每行作为一个字典，列名作为键，列值为数字或文本。",
    _TRANSFORMED,
    {
        "DictVectorizer": ("字典向量化", {}),
        "FeatureHasher": ("特征哈希", {"n_features": 32}),
    },
)
_add(
    "preprocessing",
    "保留一列非空文本。按字符提取特征，ngram_range 可填 [1, 2]。",
    _TRANSFORMED,
    {
        "CountVectorizer": ("词频向量化", {"analyzer": "char", "max_features": 1024}),
        "TfidfVectorizer": (
            "文本 TF-IDF 向量化",
            {"analyzer": "char", "max_features": 1024},
        ),
        "HashingVectorizer": ("文本哈希向量化", {"analyzer": "char", "n_features": 32}),
    },
)
_add(
    "preprocessing",
    "保留一列 JPEG 或 PNG 图片内容。统一缩放至 16 × 16，patch_size 是图块的高和宽。",
    "每个图块一行，包含原行号、图块编号、展平的 RGB 像素和原有目标。",
    {"PatchExtractor": ("提取图片图块", {"patch_size": [4, 4], "max_patches": 2})},
)

_CHAIN = "数值列。可组合 StandardScaler、MinMaxScaler、MaxAbsScaler、RobustScaler、Normalizer、Binarizer 和 PCA。"
_add(
    "composition",
    _CHAIN + " steps 按顺序写算法名，transformer_list 并行计算后拼接。",
    _TRANSFORMED,
    {
        "Pipeline": ("串联特征转换", {"steps": ["StandardScaler", "PCA"]}),
        "FeatureUnion": (
            "并联特征转换",
            {"transformer_list": ["StandardScaler", "Normalizer"]},
        ),
    },
)
_add(
    "composition",
    _CHAIN
    + " 每个 transformers 配置项用 method 选算法，columns 选列，省略列名时处理全部特征。",
    _TRANSFORMED,
    {
        "ColumnTransformer": (
            "按列组合转换",
            {"transformers": [{"method": "StandardScaler"}]},
        )
    },
)
_add(
    "composition",
    _CHAIN + " 先在当前表上拟合 estimator，再冻结并转换本表。",
    _TRANSFORMED,
    {"FrozenEstimator": ("冻结转换器", {"estimator": "StandardScaler"})},
)
_SEARCH = "数值列和一个目标列。estimator 可选 LogisticRegression（分类，调 C）或 Ridge（回归，调 alpha）。每个参数提供一组候选值，最多 256 种组合。"
_add(
    "composition",
    _SEARCH,
    "每个候选一行，列出排名、参数、交叉验证的平均分和标准差。分数越高排名越靠前。",
    {
        "GridSearchCV": (
            "交叉验证网格搜索",
            {
                "estimator": "LogisticRegression",
                "cv": 3,
                "param_grid": {"C": [0.1, 1, 10]},
            },
        ),
        "RandomizedSearchCV": (
            "交叉验证随机搜索",
            {
                "estimator": "LogisticRegression",
                "cv": 3,
                "n_iter": 2,
                "param_distributions": {"C": [0.1, 1, 10]},
            },
        ),
    },
    target=True,
)
