"""区分工作流的任务选项和算法面板中可搜索的任务。"""

from .specs import TaskSpec

# 旧工作流和模型存档继续使用这两个任务名。auto 是选择方式。
EXECUTION_LABELS = {"classification": "分类", "regression": "回归"}

LEARNING_MODES = {
    "supervised": "监督学习",
    "unsupervised": "无监督学习",
    "semi_supervised": "半监督学习",
    "self_supervised": "自监督学习",
    "reinforcement": "强化学习",
}

TASKS = {
    "binary": TaskSpec("二分类", "classification"),
    "multiclass": TaskSpec("多分类", "classification"),
    "regression": TaskSpec("回归", "regression"),
    "quantile": TaskSpec("分位数回归"),
    "multilabel": TaskSpec("多标签分类"),
    "multioutput": TaskSpec("多目标回归"),
    "forecasting": TaskSpec("时间序列预测"),
    "detection": TaskSpec("目标检测"),
    "segmentation": TaskSpec("语义分割"),
    "ner": TaskSpec("命名实体识别"),
    "matching": TaskSpec("语义匹配"),
    "retrieval": TaskSpec("语义检索"),
    "extraction": TaskSpec("特征提取"),
    "clustering": TaskSpec("聚类"),
    "reduction": TaskSpec("降维"),
    "anomaly_detection": TaskSpec("异常检测"),
    "density_estimation": TaskSpec("密度估计"),
    "ranking": TaskSpec("排序"),
}


def task_field():
    """划分、训练和评估各持有一份可独立编辑的参数声明。"""
    labels = {"auto": "自动判断", **EXECUTION_LABELS}
    return {
        "kind": "choice",
        "label": "预测任务",
        "default": "auto",
        "options": list(labels),
        "optionLabels": labels,
    }
