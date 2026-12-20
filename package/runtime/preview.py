"""将拼图的运行结果整理为画布可以显示的摘要、指标和分页表格。"""

import polars as pl

from package.nodes.evaluate.execute import Report
from package.nodes.evaluate.preview import preview as report_preview
from package.nodes.prepare.preview import preview as feature_preview
from package.nodes.split.execute import Split
from package.nodes.split.preview import preview as split_preview
from package.nodes.train.preview import preview as model_preview
from package.shared import table_preview
from package.shared._error.parameters import check_integer
from package.shared._error.preview import unsupported_result
from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.training import Fitted, TrainingResult


def _table(key, label, page):
    return {"key": key, "label": label, **page}


def _stat(label, value):
    return {"label": label, "value": table_preview.display_value(value)}


def preview_result(value, *, offset=0, limit=25) -> dict:
    """从第 offset 行开始取每张表的当前页，行号从 0 开始。"""
    check_integer("offset", offset, "起始行", 0, 2**31 - 1)
    check_integer("limit", limit, "每页行数", 1, 100)
    tables, stats = [], []
    if isinstance(value, pl.DataFrame):
        info = table_preview.preview(value, offset, limit)
        stats = info["stats"]
        tables.append(_table("table", "数据表", info))
    elif isinstance(value, Split):
        info = split_preview(value, offset, limit)
        if info["folds"] > 1:
            stats = [_stat("当前折", info["fold"]), _stat("总折数", info["folds"])]
        tables = [
            _table("first", "数据切片一", info["first"]),
            _table("second", "数据切片二", info["second"]),
        ]
    elif isinstance(value, Prepared):
        info = feature_preview(value, offset, limit)
        stats = [_stat("目标列", info["target"])]
        tables.append(_table("train", "学习规则的数据", info["train"]))
        if info["valid"] is not None:
            tables.append(_table("valid", "按规则处理的数据", info["valid"]))
    elif isinstance(value, Report):
        info = report_preview(value, offset, limit)
        stats = [_stat(item["label"], item["value"]) for item in info["stats"]]
        if info["folds"]["total"]:
            tables.append(_table("folds", "各折得分", info["folds"]))
    elif isinstance(value, (TrainingResult, Fitted, Preprocessor)):
        # 预测表由独立出口按需生成。查看模型时只读取特征名称和训练规模。
        if isinstance(value, Preprocessor):
            info = feature_preview(value)
            stats.append(_stat("处理步骤数", info["steps"]))
        else:
            info = model_preview(value)
            stats.append(_stat("模型", info["model"]))
        stats.extend(
            [
                _stat("训练行数", info["rows"]),
                _stat("目标列", info["target"]),
                _stat("特征数", len(info["columns"])),
            ]
        )
        return {
            "summary": info["summary"],
            "stats": stats,
            "tables": [],
            "columns": info["columns"],
        }
    else:
        unsupported_result()
    return {"summary": info["summary"], "stats": stats, "tables": tables}
