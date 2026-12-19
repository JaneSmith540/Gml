"""复用训练拼图的预测表。"""

from package.shared._error.prediction import check_fitted


def predict_table(data):
    check_fitted(data, port="data")
    return data.predictions
