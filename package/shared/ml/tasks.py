"""按学习场景介绍任务，区分可训练的任务和仅供浏览的任务。"""

from .._error.parameters import check_quantiles
from .specs import SceneSpec, TaskDetails, TaskSpec

# 旧工作流和模型存档继续使用这两个任务名。auto 是选择方式。
EXECUTION_LABELS = {"classification": "分类", "regression": "回归"}

# 有独立拼图的任务只提供入口指引，不写入「训练模型」的预测任务。
TASK_PIECES = {"text_similarity": "文本相似度", "extraction": "提取特征"}

LEARNING_MODES = {
    "supervised": "监督学习",
    "unsupervised": "无监督学习",
    "semi_supervised": "半监督学习",
    "self_supervised": "自监督学习",
    "reinforcement": "强化学习",
    "few_shot": "少样本学习",
    "zero_shot": "零样本学习",
}

TASKS = {
    "binary": TaskSpec("二分类", "classification"),
    "multiclass": TaskSpec("多分类", "classification"),
    "regression": TaskSpec("回归", "regression"),
    "quantile": TaskSpec("分位数回归", "quantile"),
    "multilabel": TaskSpec("多标签分类", "multilabel"),
    "multioutput": TaskSpec("多目标回归", "multioutput"),
    "forecasting": TaskSpec("时间序列预测", "forecasting"),
    "text_classification": TaskSpec("文本分类", "classification"),
    "text_regression": TaskSpec("文本回归", "regression"),
    "image_classification": TaskSpec("图像分类", "classification"),
    "image_regression": TaskSpec("图像回归", "regression"),
    "image_text_classification": TaskSpec("图文联合分类", "classification"),
    "image_text_regression": TaskSpec("图文联合回归", "regression"),
    "detection": TaskSpec("目标检测"),
    "segmentation": TaskSpec("语义分割"),
    "ner": TaskSpec("命名实体识别"),
    "text_similarity": TaskSpec("文本匹配"),
    "matching": TaskSpec("语义匹配"),
    "retrieval": TaskSpec("语义检索"),
    "extraction": TaskSpec("特征提取"),
    "clustering": TaskSpec("聚类"),
    "reduction": TaskSpec("降维"),
    "anomaly_detection": TaskSpec("异常检测"),
    "density_estimation": TaskSpec("密度估计"),
    "ranking": TaskSpec("排序"),
}

# 每个目标各有一列实际值和预测值，列的含义由任务决定。
MULTI_TARGET_TASKS = ("multilabel", "multioutput")

# 学习场景用于浏览任务。模型实际需要的输入组合仍由模型声明。
SCENES = {
    "tabular": SceneSpec(
        "表格学习",
        {
            "binary": TaskDetails(
                "根据邮件长度和链接数量，判断一封邮件是不是垃圾邮件。",
                "表格或已处理的特征，目标列恰好有两个类别",
                "目标列、算法和模型参数",
                "分类模型和预测表。模型支持时，预测表还包含各类别的概率。",
            ),
            "multiclass": TaskDetails(
                "根据花瓣和花萼的尺寸，判断一朵鸢尾花属于三个品种中的哪一种。",
                "表格或已处理的特征，目标列至少有三个类别",
                "目标列、算法和模型参数",
                "分类模型和预测表。模型支持时，预测表还包含各类别的概率。",
            ),
            "regression": TaskDetails(
                "根据房屋面积、楼层和房龄预测房价。",
                "表格或已处理的特征，目标列为数值列",
                "目标列、算法和模型参数",
                "回归模型和每行的数值预测",
            ),
            "quantile": TaskDetails(
                "估计同一路线的配送时间中位数和第 90 百分位数。",
                "表格和一个数值目标列",
                "在模型参数中填写一个或多个分位数，如 0.1、0.5、0.9。默认 0.5 表示中位数。",
                "每个分位数分别输出一列预测值。",
            ),
            "multilabel": TaskDetails(
                "根据购买记录，为同一位顾客标出多个感兴趣的商品类别。",
                "表格或已处理的特征，每个标签占一列。用 1 表示有，0 表示没有，也可使用布尔值。",
                "选择至少两个目标列，设置算法和模型参数。",
                "每个标签分别输出预测结果和命中概率。",
            ),
            "multioutput": TaskDetails(
                "根据户型和朝向，同时预测一栋楼的供暖和制冷能耗。",
                "表格或已处理的特征，每个目标占一列，数值须有限且无缺失。",
                "选择至少两个数值目标列，设置算法和模型参数。",
                "每个目标分别输出一列预测值。",
            ),
        },
    ),
    "time_series": SceneSpec(
        "时间序列",
        {
            "forecasting": TaskDetails(
                "用过去一年的销量预测每家门店未来 7 天的销量。",
                "每条序列按时间升序排列，间隔固定。时间列用整数或日期，目标列用数值。",
                "指定时间列、目标列和预测步数。多条序列还要选序列标识列。",
                "每条序列未来各步的时间和预测值。接入验证表时与实际值对照。",
            ),
        },
    ),
    "multimodal": SceneSpec(
        "多模态学习",
        {
            "text_classification": TaskDetails(
                "根据客服留言判断用户想查物流、申请退款还是咨询商品。",
                "一列非空文本和一列类别标签，训练集至少有两个类别",
                "选择文本列、目标列和分类算法。",
                "每条文本的预测类别和各类别的概率。",
            ),
            "text_regression": TaskDetails(
                "根据二手商品描述估算成交价。",
                "一列非空文本和一列数值目标，目标值须有限且无缺失",
                "选择文本列、目标列和回归算法。",
                "每条文本对应一个预测值。",
            ),
            "image_classification": TaskDetails(
                "根据颜色和轮廓判断图片中的交通标志类别。",
                "一列 JPEG 或 PNG 图片和一列类别标签，训练集至少有两个类别",
                "在「读取本地表格」中选择按类别分文件夹的图片 ZIP，指定图片列和目标列。",
                "每张图片的预测类别和各类别的概率。",
            ),
            "image_regression": TaskDetails(
                "从俯拍图片估计草地覆盖率。",
                "一列 JPEG 或 PNG 图片和一列数值目标，目标值须有限且无缺失",
                "选择图片列和目标列。使用图片 ZIP 时，将图片和 labels.csv 直接放在根目录。",
                "每张图片对应一个预测值。",
            ),
            "image_text_classification": TaskDetails(
                "根据商品图片和描述判断商品类别。",
                "每行一张 JPEG 或 PNG 图片、一段非空文本和一个类别标签，训练集至少有两个类别",
                "选择图片列、文本列和目标列。使用图片 ZIP 时，在根目录放入 texts.csv。",
                "每组图文的预测类别和各类别的概率。",
            ),
            "image_text_regression": TaskDetails(
                "根据商品照片和卖家描述估算成交价。",
                "每行一张 JPEG 或 PNG 图片、一段非空文本和一个有限数值目标",
                "选择图片列、文本列和目标列。使用图片 ZIP 时，将图片、texts.csv 和 labels.csv 放在根目录。",
                "每组图文对应一个预测值。",
            ),
            "detection": TaskDetails(
                "在路口照片中框出每一辆汽车和每一位行人。",
                "图像、物体类别和位置标注",
                "类别列表和置信度阈值",
                "图中各物体的边界框、类别和置信度",
            ),
            "segmentation": TaskDetails(
                "在航拍图中逐像素标出道路和建筑物。",
                "图像和逐像素标注的掩码",
                "类别列表和掩码编码方式",
                "每个像素的预测类别",
            ),
            "ner": TaskDetails(
                "从一篇报道中找出人名、地名和机构名。",
                "文本、实体的起止位置和类型标注",
                "实体类型列表",
                "识别出的实体、位置和类型",
            ),
            "text_similarity": TaskDetails(
                "在「添加拼图」中搜索「文本相似度」，逐行核对两个来源的商品名称。仅比较字符，不判断同义词。",
                "同一张表中两列非空文本",
                "选择两列文本，设置 0 到 1 之间的匹配阈值。",
                "原表追加「相似度」和「是否匹配」两列。",
            ),
            "matching": TaskDetails(
                "判断一张商品图片与一段商品描述是否相符。",
                "成对的文本或图像，如一张图片和一段描述",
                "配对列和匹配阈值",
                "每对样本的相似度或匹配结果",
            ),
            "retrieval": TaskDetails(
                "输入一句描述，从图库中找出最符合描述的图片。",
                "查询内容和候选文本或图像",
                "返回结果的数量和相似度算法",
                "按相关性排序的候选结果",
            ),
            "extraction": TaskDetails(
                "在「添加拼图」中搜索「提取特征」，将商品图片和描述转为数字，交给随机森林等模型。",
                "一张包含图片或文本的表，可另接验证表",
                "选择图片列、文本列或两者。训练时还需指定目标列。",
                "可直接用于训练的特征、数值特征表和处理规则。",
            ),
        },
    ),
    "extension": SceneSpec(
        "扩展任务",
        {
            "clustering": TaskDetails(
                "按消费习惯把顾客分成几组。",
                "样本的特征表",
                "聚类算法及其参数，如簇数",
                "每个样本所属的簇",
            ),
            "reduction": TaskDetails(
                "把上百个特征压缩到二维，在散点图中观察样本分布。",
                "高维特征表",
                "目标维数",
                "降维后的特征表",
            ),
            "anomaly_detection": TaskDetails(
                "从设备运行记录中找出异常读数。",
                "待检查的样本特征",
                "异常判定阈值",
                "每个样本的异常分数或异常标记",
            ),
            "density_estimation": TaskDetails(
                "根据历史配送记录估计配送时长的概率密度曲线。",
                "样本的数值特征",
                "估计方法及其参数，如核密度估计的带宽",
                "各采样点的概率密度",
            ),
            "ranking": TaskDetails(
                "按相关性排列每次搜索返回的商品。",
                "按查询分组的候选项、特征和相关性标注",
                "分组列和相关性列",
                "各组内候选项的得分和顺序",
            ),
        },
    ),
}

# 只有已接入执行器的场景才能选用。同名任务在不同场景下单独登记。
TRAINING_SCENES = {
    "tabular": SCENES["tabular"].tasks.keys(),
    "time_series": SCENES["time_series"].tasks.keys(),
    "multimodal": (
        "text_classification",
        "text_regression",
        "image_classification",
        "image_regression",
        "image_text_classification",
        "image_text_regression",
    ),
}
TRAINING_TASKS = {
    key: TASKS[key].execution
    for tasks in TRAINING_SCENES.values()
    for key in tasks
    if TASKS[key].execution is not None
}


def task_label(task: str) -> str:
    return TASKS[task].label if task in TASKS else EXECUTION_LABELS[task]


def normalize_quantiles(value, *, field="kwargs.quantile") -> tuple[float, ...]:
    """按填写顺序保留分位数。训练、预测列和评估使用同一套规则。"""
    levels = value if isinstance(value, (list, tuple)) else [value]
    check_quantiles(levels, field)
    return tuple(float(level) for level in levels)


def quantile_column(level: float) -> str:
    return f"分位数_{level}"


def actual_label_column(label: str) -> str:
    return f"实际_{label}"


def predicted_label_column(label: str) -> str:
    return f"预测_{label}"


def probability_label_column(label: str) -> str:
    return f"概率_{label}"


def _scene_task(scene: str, key: str, details: TaskDetails):
    # 指标校验也要读取任务名，构建训练面板时再加载指标。
    from .metrics import METRICS, metric_keys

    execution = (
        TRAINING_TASKS.get(key) if key in TRAINING_SCENES.get(scene, ()) else None
    )
    metrics = metric_keys(execution) if execution else ()
    return {
        "id": key,
        "label": task_label(key),
        "available": execution is not None,
        **({"piece": TASK_PIECES[key]} if key in TASK_PIECES else {}),
        "execution": execution,
        "example": details.example,
        "inputs": details.inputs,
        "parameters": details.parameters,
        "outputs": details.outputs,
        "metrics": [METRICS[m].label for m in metrics],
    }


def task_field(*, training: bool = False):
    """只有「训练模型」选择具体任务。划分和评估沿用通用任务名。"""
    labels = {"auto": "自动判断"}
    field = {"kind": "choice", "label": "预测任务", "default": "auto"}
    if training:
        labels["classification"] = EXECUTION_LABELS["classification"]
        labels.update({key: TASKS[key].label for key in TRAINING_TASKS})
        field["scenes"] = [
            {
                "id": scene,
                "label": spec.label,
                "tasks": [
                    _scene_task(scene, key, details)
                    for key, details in spec.tasks.items()
                ],
            }
            for scene, spec in SCENES.items()
        ]
    else:
        labels.update(EXECUTION_LABELS)
    return {**field, "options": list(labels), "optionLabels": labels}
