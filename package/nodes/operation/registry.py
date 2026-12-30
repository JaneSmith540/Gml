"""可执行算法、输入限制和结果含义。打开编辑器时无需加载 sklearn。"""

TASKS = {
    "clustering": "聚类",
    "anomaly_detection": "异常检测",
    "density_estimation": "密度估计",
    "neighbors": "近邻搜索",
    "covariance": "协方差估计",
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
