"""复用训练拼图的预测表。"""

from package.shared._error.prediction import check_prediction_table
from package.shared.training import TrainingResult


def predict_table(data):
    if isinstance(data, TrainingResult):
        return data.predictions
    check_prediction_table(data)
    return data
