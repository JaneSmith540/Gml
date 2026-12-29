"""任务决定输出和指标，输入模态决定如何读取数据。"""

from .._error.parameters import check_quantiles
from .specs import TaskDetails, TaskSpec

# 旧工作流和模型存档继续使用这两个任务名。auto 是选择方式。
EXECUTION_LABELS = {"classification": "分类", "regression": "回归"}

# 有独立拼图的任务只提供入口指引，不写入「训练模型」的预测任务。
TASK_PIECES = {
    "text_similarity": "文本相似度",
    "matching": "文本相似度",
    "extraction": "提取特征",
}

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
    "classification": TaskSpec("分类", "classification"),
    "binary": TaskSpec("二分类", "classification"),
    "multiclass": TaskSpec("多分类", "classification"),
    "regression": TaskSpec("回归", "regression"),
    "quantile": TaskSpec("分位数回归", "quantile"),
    "multilabel": TaskSpec("多标签分类", "multilabel"),
    "multioutput": TaskSpec("多目标回归", "multioutput"),
    "forecasting": TaskSpec("时间序列预测", "forecasting"),
    "detection": TaskSpec("目标检测"),
    "segmentation": TaskSpec("分割"),
    "ner": TaskSpec("实体识别"),
    "text_similarity": TaskSpec("文本匹配"),
    "matching": TaskSpec("匹配"),
    "retrieval": TaskSpec("检索"),
    "extraction": TaskSpec("特征提取"),
    "clustering": TaskSpec("聚类"),
    "reduction": TaskSpec("降维"),
    "anomaly_detection": TaskSpec("异常检测"),
    "density_estimation": TaskSpec("密度估计"),
    "ranking": TaskSpec("排序"),
}

# 每个目标各有一列实际值和预测值，列的含义由任务决定。
MULTI_TARGET_TASKS = ("multilabel", "multioutput")

# 旧文件把输入模态写进了任务名。只在读取和展示旧工作流时解析这六个值。
LEGACY_TASKS = {
    "text_classification": TaskSpec("文本分类", "classification"),
    "text_regression": TaskSpec("文本回归", "regression"),
    "image_classification": TaskSpec("图像分类", "classification"),
    "image_regression": TaskSpec("图像回归", "regression"),
    "image_text_classification": TaskSpec("图文联合分类", "classification"),
    "image_text_regression": TaskSpec("图文联合回归", "regression"),
}

# 一级任务按用户想得到的结果排列。只有能直接训练的任务才有细分选项。
TASK_DESCRIPTIONS = {
    "classification": "每条数据属于哪一类，或有哪些标签",
    "regression": "一个或多个数值，或指定分位点的数值",
    "forecasting": "未来一段时间的值或预测区间",
    "detection": "物体在哪里，是什么",
    "segmentation": "每个像素或区域属于哪一类",
    "ner": "文本中哪些片段是人名、地名等",
    "matching": "给定的两项有多相似。当前可比较两段文本的字面相似度。",
    "retrieval": "从候选库找出最相关的几项。安装 sklearn 后，可用「近邻搜索」查找同一张表中距离最近的样本。",
    "ranking": "一组候选项应该怎么排",
    "extraction": "把原始内容变成可复用的特征",
    "clustering": "没有标签时，哪些样本自然成组",
    "reduction": "用更少的维度表示样本",
    "anomaly_detection": "哪些样本不寻常",
    "density_estimation": "样本在不同区域出现得有多密集",
}

TASK_FAMILIES = {
    "classification": ("classification", "binary", "multiclass", "multilabel"),
    "regression": ("regression", "quantile", "multioutput"),
    "forecasting": ("forecasting",),
}

TRAINING_TASKS = {
    key: TASKS[key].execution for group in TASK_FAMILIES.values() for key in group
}

TASK_DETAILS = {
    "classification": TaskDetails(
        "判断每条样本属于哪个类别。",
        "一列类别标签，训练集至少有两个类别",
        "选择输入模态、目标列和分类算法。",
        "每行的预测类别。模型支持时还会输出各类别的概率。",
    ),
    "binary": TaskDetails(
        "根据邮件长度和链接数量，判断一封邮件是不是垃圾邮件。",
        "目标列恰好有两个类别",
        "目标列、算法和模型参数",
        "分类模型和预测表。模型支持时，预测表还包含各类别的概率。",
    ),
    "multiclass": TaskDetails(
        "根据花瓣和花萼的尺寸，判断一朵鸢尾花属于三个品种中的哪一种。",
        "目标列至少有三个类别",
        "目标列、算法和模型参数",
        "分类模型和预测表。模型支持时，预测表还包含各类别的概率。",
    ),
    "multilabel": TaskDetails(
        "根据购买记录，为同一位顾客标出多个感兴趣的商品类别。",
        "表格或已处理的特征，每个标签占一列。用 1 表示有，0 表示没有，也可使用布尔值。",
        "选择至少两个目标列，设置算法和模型参数。",
        "每个标签分别输出预测结果和命中概率。",
    ),
    "regression": TaskDetails(
        "根据房屋面积、楼层和房龄预测房价。",
        "表格或已处理的特征，目标列为数值列",
        "目标列、算法和模型参数",
        "回归模型和每行的数值预测",
    ),
    "multioutput": TaskDetails(
        "根据户型和朝向，同时预测一栋楼的供暖和制冷能耗。",
        "表格或已处理的特征，每个目标占一列，数值须有限且无缺失。",
        "选择至少两个数值目标列，设置算法和模型参数。",
        "每个目标分别输出一列预测值。",
    ),
    "quantile": TaskDetails(
        "估计同一路线的配送时间中位数和第 90 百分位数。",
        "一个数值目标列",
        "在模型参数中填写一个或多个分位数，如 0.1、0.5、0.9。默认 0.5 表示中位数。",
        "每个分位数分别输出一列预测值。",
    ),
    "forecasting": TaskDetails(
        "用过去一年的销量预测每家门店未来 7 天的销量。",
        "每条序列按时间升序排列，间隔固定。时间列用整数或日期，目标列用数值。",
        "指定时间列、目标列和预测步数。多条序列还要选序列标识列。",
        "每条序列未来各步的时间和预测值。接入验证表时与实际值对照。",
    ),
}


def task_label(task: str) -> str:
    return (TASKS[task] if task in TASKS else LEGACY_TASKS[task]).label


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


def _variant(key):
    from .metrics import METRICS, metric_keys

    details = TASK_DETAILS[key]
    execution = TRAINING_TASKS[key]
    return {
        "id": key,
        "label": {"classification": "单标签", "regression": "单目标"}.get(
            key, task_label(key)
        ),
        "execution": execution,
        "example": details.example,
        "inputs": details.inputs,
        "parameters": details.parameters,
        "outputs": details.outputs,
        "metrics": [METRICS[m].label for m in metric_keys(execution)],
    }


def task_field(*, training: bool = False):
    """训练先选任务，再选输出形式。划分和评估仍使用通用任务名。"""
    labels = {"auto": "自动判断"}
    field = {"kind": "choice", "label": "预测任务", "default": "auto"}
    if training:
        labels.update({key: TASKS[key].label for key in TRAINING_TASKS})
        field["families"] = [
            {
                "id": family,
                "label": task_label(family),
                "description": description,
                "tasks": [_variant(key) for key in TASK_FAMILIES.get(family, ())],
                **({"piece": TASK_PIECES[family]} if family in TASK_PIECES else {}),
            }
            for family, description in TASK_DESCRIPTIONS.items()
        ]
    else:
        labels.update(EXECUTION_LABELS)
    return {**field, "options": list(labels), "optionLabels": labels}
