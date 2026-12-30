# 用「算法处理」分析一张表

「算法处理」接收一张表，按所选任务运行 sklearn 算法，输出一张结果表。要对新数据反复使用同一组处理规则，请用「处理特征」。要保存用于预测的模型，请用「训练模型」。

## 试一次聚类

1. 接入「sklearn 内置数据集」，选择鸢尾花数据集。
2. 在「数据处理」中添加「算法处理」，接入数据表。
3. 选择「聚类」和 `KMeans`。展开「高级参数」，在「算法参数」中填写 `{"n_clusters": 3}`。
4. 运行至此。结果有 150 行，原表多出一列「簇编号」。簇编号由算法分配，与样本原有类别的编号无关。

「目标列」默认沿用上游的单个目标，或使用名为 `target` 的列。目标列和「忽略的列」都不进入特征。降维、特征选择和转换会保留原目标列及对应行号。「算法参数」接收 JSON 对象，未填写的参数采用拼图提示的默认值，其余沿用 sklearn 默认值。支持 `random_state` 的算法默认使用 42。

### 在划分数据时决定验证方式

拼图在整张输入表上拟合。做独立验证时，先划分数据，避免提前用到验证集。分别对两张表运行「算法处理」会分别拟合，两份结果的特征或编号可能不同。需要共享处理规则时，请把训练表和验证表接到同一块「处理特征」上。

任务和验证方法分开选择。预测未来股价时，可用滚动窗口模拟逐期预测。如果数据量有限，研究设计可能采用交叉验证。选哪种划分，要检查每折训练时能否看到预测时还拿不到的信息。搜索算法的 `cv` 在输入表内部划分，不能代替独立验证，也不会自动按时间划分。

## 按结果选择算法

下表覆盖 scikit-learn 1.8.0 的 `all_estimators()` 中除分类器和回归器外的 109 个类。一个类只登记一个入口，按输出结果归类。分类器和回归器请到「训练模型」中选择。

| 任务 | 输入和结果 | 算法 |
|---|---|---|
| 聚类 | 数值列，原表追加簇编号。密度聚类可用负数表示未分组的样本 | `KMeans`、`MiniBatchKMeans`、`BisectingKMeans`、`AffinityPropagation`、`AgglomerativeClustering`、`Birch`、`DBSCAN`、`HDBSCAN`、`MeanShift`、`OPTICS`、`SpectralClustering` |
| 聚类 | 正数矩阵，行和列都分组，结果列出各行和各列的簇编号 | `SpectralBiclustering`、`SpectralCoclustering` |
| 降维 | 数值特征分解、投影或合并 | `PCA`、`IncrementalPCA`、`KernelPCA`、`SparsePCA`、`MiniBatchSparsePCA`、`TruncatedSVD`、`FastICA`、`FactorAnalysis`、`DictionaryLearning`、`MiniBatchDictionaryLearning`、`GaussianRandomProjection`、`SparseRandomProjection`、`FeatureAgglomeration` |
| 降维 | 非负数值列，输出分解或主题特征 | `NMF`、`MiniBatchNMF`、`LatentDirichletAllocation` |
| 降维 | 用 `dictionary` 里的向量进行稀疏编码，向量长度等于特征数。默认使用单位矩阵 | `SparseCoder` |
| 降维 | 数值列，输出嵌入坐标。近邻数或困惑度要小于样本数 | `ClassicalMDS`、`MDS`、`TSNE`、`Isomap`、`LocallyLinearEmbedding`、`SpectralEmbedding` |
| 降维 | 前者需要一个数值目标，后者需要分类目标。结果只取特征投影 | `PLSSVD`、`NeighborhoodComponentsAnalysis` |
| 异常检测 | 原表追加「是否异常」和「异常分数」。分数越高越异常 | `IsolationForest`、`OneClassSVM`、`SGDOneClassSVM`、`LocalOutlierFactor`、`EllipticEnvelope` |
| 密度估计 | 原表追加对数密度。混合模型还会给出成分编号 | `KernelDensity`、`GaussianMixture`、`BayesianGaussianMixture` |
| 近邻搜索 | 一行一条有向邻接关系，排除样本自己，行号从 1 开始 | `NearestNeighbors`、`KNeighborsTransformer`、`RadiusNeighborsTransformer` |
| 协方差估计 | 数值列，输出以特征名标记的协方差矩阵 | `EmpiricalCovariance`、`ShrunkCovariance`、`LedoitWolf`、`OAS`、`MinCovDet`、`GraphicalLasso`、`GraphicalLassoCV` |
| 特征选择 | 按方差筛选，无需目标 | `VarianceThreshold` |
| 特征选择 | 需要目标，`score_func` 可选 `f_classif`、`f_regression` 或非负特征分类用的 `chi2` | `SelectKBest`、`SelectPercentile`、`GenericUnivariateSelect`、`SelectFdr`、`SelectFpr`、`SelectFwe` |
| 特征选择 | 按基础模型筛选，保留入选列 | `SelectFromModel`、`RFE`、`RFECV`、`SequentialFeatureSelector` |
| 特征转换 | 缩放、归一化和数值变换，`func` 可选 `log1p`、`sqrt`、`square`、`abs` | `StandardScaler`、`MinMaxScaler`、`MaxAbsScaler`、`RobustScaler`、`Normalizer`、`Binarizer`、`QuantileTransformer`、`PowerTransformer`、`FunctionTransformer` |
| 特征转换 | 填补缺失的数值或标出缺失位置 | `SimpleImputer`、`KNNImputer`、`MissingIndicator` |
| 特征转换 | 展开特征、分箱或构造嵌入。伯努利受限玻尔兹曼机要求输入在 0 至 1 之间 | `PolynomialFeatures`、`SplineTransformer`、`KBinsDiscretizer`、`RandomTreesEmbedding`、`BernoulliRBM` |
| 特征转换 | 按行内积构造线性核并中心化，或生成核近似特征 | `KernelCenterer`、`RBFSampler`、`Nystroem`、`PolynomialCountSketch`、`AdditiveChi2Sampler`、`SkewedChi2Sampler` |
| 特征转换 | 类别编码。目标编码还需要单独提供目标列 | `OneHotEncoder`、`OrdinalEncoder`、`TargetEncoder` |
| 特征转换 | 保留一列待编码标签，多标签用逗号分隔。把这一列当作输入特征 | `LabelEncoder`、`LabelBinarizer`、`MultiLabelBinarizer` |
| 特征转换 | 逐行把列名和值组成字典，再向量化 | `DictVectorizer`、`FeatureHasher` |
| 特征转换 | 前三种接收一列非空文本，默认按字符提取。最后一种接收非负词频矩阵 | `CountVectorizer`、`TfidfVectorizer`、`HashingVectorizer`、`TfidfTransformer` |
| 特征转换 | 接收一列 JPEG 或 PNG 内容，缩放到 16 × 16，输出每个图块的原行号、编号、RGB 像素和原有目标 | `PatchExtractor` |
| 组合与搜索 | 串联、并联、按列组合或冻结转换器，输出特征表 | `Pipeline`、`FeatureUnion`、`ColumnTransformer`、`FrozenEstimator` |
| 组合与搜索 | 用目标列对候选参数交叉验证，输出排名、参数、平均分和标准差 | `GridSearchCV`、`RandomizedSearchCV` |

## 设置组合和参数搜索

组合转换限于 `StandardScaler`、`MinMaxScaler`、`MaxAbsScaler`、`RobustScaler`、`Normalizer`、`Binarizer`、`PCA`。每个步骤可以写算法名，或写含有 `method` 和 `kwargs` 的对象。一次最多 16 步。

| 入口 | 「算法参数」示例 |
|---|---|
| `Pipeline` 先标准化，再降到二维 | `{"steps":["StandardScaler",{"method":"PCA","kwargs":{"n_components":2}}]}` |
| `FeatureUnion` 并排输出两组特征 | `{"transformer_list":["StandardScaler","Normalizer"]}` |
| `ColumnTransformer` 仅缩放年龄列 | `{"transformers":[{"method":"MinMaxScaler","columns":["年龄"]}]}` |
| `FrozenEstimator` 在本表上拟合并冻结转换器后，再转换本表 | `{"estimator":"StandardScaler"}` |

特征选择和参数搜索支持 `LogisticRegression` 做分类、`Ridge` 做回归。用 `estimator_params` 设置基础模型参数。搜索时，候选值必须是列表，组合数最多 256，折数为 2 到 20，不能超过样本数。分类时还要保证每类有足够的样本。

| 入口 | 「算法参数」示例 |
|---|---|
| `GridSearchCV` 比较三个正则化强度 | `{"estimator":"Ridge","param_grid":{"alpha":[0.1,1,10]},"cv":3}` |
| `RandomizedSearchCV` 随机抽取两组候选 | `{"estimator":"LogisticRegression","param_distributions":{"C":[0.1,1,10]},"n_iter":2,"cv":3}` |

## 数据和参数限制

- 一般算法要求有限数值。请先填补空值，把不参与计算的编号和文本列填入「忽略的列」。
- 输入特征表和展开的结果表按 2000 万个单元格检查，转换结果最多 1 万个特征。部分算法还要构造样本之间或特征之间的矩阵，输入很窄也可能超过限制。可先减少样本数或列数。
- 只接受内置类名和普通 JSON 参数。不能通过参数指定导入路径、外部文件、缓存目录或回调函数。文本向量化直接读取单元格，不读取文件路径。
- 搜索和组合只返回本次计算的结果表。要保留模型版本，请在「训练模型」中使用选定的参数。
