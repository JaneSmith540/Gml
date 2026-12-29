"""预测时复用模型已学到的预处理规则。"""

import polars as pl

from package.shared.prediction import predict_rows


def infer_table(data: pl.DataFrame, model, *, id_column="") -> pl.DataFrame:
    """按输入行序输出编号和预测结果。分位数回归为每个分位数输出一列。"""
    return predict_rows(data, model, id_column=id_column)
