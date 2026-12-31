"""将拼图的运行结果整理为画布可以显示的摘要、指标和分页表格。"""

from dataclasses import replace

import polars as pl

from package.nodes.custom.preview import preview as custom_preview
from package.nodes.define.preview import preview as definition_preview
from package.nodes.evaluate.execute import Report
from package.nodes.evaluate.preview import folds_table
from package.nodes.evaluate.preview import preview as report_preview
from package.nodes.prepare.preview import preview as feature_preview
from package.nodes.split.execute import Split
from package.nodes.split.preview import preview as split_preview
from package.nodes.train.preview import model_details, preview as model_preview
from package.shared import table_preview
from package.shared._error.parameters import check_integer
from package.shared._error.preview import (
    unavailable_fold,
    unavailable_table,
    unsupported_result,
)
from package.shared.folds import FoldSource
from package.shared.model_options import ModelDefinition
from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.rows import changed_columns, copy_prediction_metadata, take_rows
from package.shared.training import Fitted, TrainingResult


def _table(key, label, page):
    return {"key": key, "label": label, **page}


def _stat(label, value):
    if isinstance(value, list):
        value = "、".join(value)
    return {"label": label, "value": table_preview.display_value(value)}


def _fold_count(table):
    # 用户的「折号」列也可能是文本或任意编号。只为从 1 连续编号的多折结果生成选项。
    if "折号" not in table or table.height < 2:
        return 0
    numbers = table["折号"]
    if not numbers.dtype.is_integer() or numbers.null_count():
        return 0
    total = numbers.max()
    if 2 <= total <= 1000 and numbers.min() == 1 and numbers.n_unique() == total:
        return total
    return 0


def _fold_view(value, fold):
    """只切换预览。下游仍使用划分拼图选定的折，整体评分保持不变。"""
    if isinstance(value, Split) and value.folds > 1:
        view = value if fold is None else value.for_fold(fold)
        return view, {"fold": view.fold, "folds": view.folds}

    source = getattr(value, "fold_source", None)
    if isinstance(source, FoldSource):
        if fold is None:
            fold = source.current
        else:
            first, second = source.plan.indices(fold)
            rows = first if value.fold_side == "first" else second
            part = take_rows(source.data, rows, columns=value.columns)
            part.target, part.task = value.target, value.task
            value = part
        return value, {"fold": fold, "folds": source.plan.folds}

    total = 0
    if isinstance(value, Report):
        total = _fold_count(value.folds)
    elif isinstance(value, pl.DataFrame) and (
        "预测值" in value
        or getattr(value, "task", "") == "forecasting"
        or getattr(value, "quantiles", ())
        or getattr(value, "labels", ())
    ):
        total = _fold_count(value)
    if not total:
        if fold is not None:
            unavailable_fold()
        return value, {}
    if fold is not None:
        check_integer("fold", fold, "预览折", 1, total)
        if isinstance(value, Report):
            value = replace(value, folds=value.folds.filter(pl.col("折号") == fold))
        else:
            selected = value["折号"] == fold
            part = value.filter(selected)
            if hasattr(value, "row_ids"):
                part.row_ids = value.row_ids.filter(selected)
            part.target = getattr(value, "target", "")
            part.task = getattr(value, "task", "auto")
            copy_prediction_metadata(value, part)
            value = part
    return value, {"fold": fold, "folds": total, "allowAllFolds": True}


def result_table(value, *, table: str, fold=None) -> pl.DataFrame:
    """按预览选择取整表，保留列类型和行号，不访问未展示的对象属性。"""
    value, _ = _fold_view(value, fold)
    if isinstance(value, pl.DataFrame) and table == "table":
        return value
    if isinstance(value, Split):
        if table == "first":
            return value.first
        if table == "second":
            return value.second
    if isinstance(value, Prepared):
        # 只传递与特征逐行对应的编号，不把原始列或目标值拼回特征表。
        if table == "train":
            return changed_columns(value.data, value.train)
        if table == "valid" and value.valid is not None:
            return changed_columns(value.other, value.valid)
    if isinstance(value, Report) and table == "folds" and value.folds.height:
        return folds_table(value)
    unavailable_table()


def preview_result(value, *, offset=0, limit=25, fold=None, custom=False) -> dict:
    """折号从 1 开始，行号从 0 开始。先选择折，再取该折的当前页。"""
    check_integer("offset", offset, "起始行", 0, 2**31 - 1)
    check_integer("limit", limit, "每页行数", 1, 100)
    if isinstance(value, ModelDefinition):
        if fold is not None:
            unavailable_fold()
        return {**definition_preview(value), "tables": []}
    if custom and not isinstance(
        value,
        (pl.DataFrame, Split, Prepared, Report, TrainingResult, Fitted, Preprocessor),
    ):
        if fold is not None:
            unavailable_fold()
        return custom_preview(value)
    value, selection = _fold_view(value, fold)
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
        if info["target"]:
            stats = [_stat("目标列", info["target"])]
        tables.append(_table("train", "学习规则的数据", info["train"]))
        if info["valid"] is not None:
            tables.append(_table("valid", "按规则处理的数据", info["valid"]))
    elif isinstance(value, Report):
        info = report_preview(value, offset, limit)
        if selection:
            info["summary"] = "整体" + info["summary"]
        if "confusionMatrix" in info:
            selection["confusionMatrix"] = info["confusionMatrix"]
        stats = [_stat(item["label"], item["value"]) for item in info["stats"]]
        if info["folds"]["total"]:
            tables.append(_table("folds", "各折得分", info["folds"]))
    elif isinstance(value, (TrainingResult, Fitted, Preprocessor)):
        # 预测表由独立出口按需生成，预览不得读取延迟预测。
        details = {}
        if isinstance(value, Preprocessor):
            info = feature_preview(value)
            stats.append(_stat("处理步骤数", info["steps"]))
        else:
            info = model_preview(value)
            details["model"] = model_details(value, info["columns"])
            stats.append(_stat("模型", info["model"]))
        stats.extend(
            [
                _stat("训练行数", info["rows"]),
                _stat("目标列", info["target"]),
            ]
        )
        if info.get("task") == "forecasting":
            stats.extend(
                [_stat("序列数", info["series"]), _stat("预测步数", info["horizon"])]
            )
            if info["period"] is not None:
                stats.append(_stat("周期长度", info["period"]))
        else:
            stats.append(_stat("特征数", len(info["columns"])))
        return {
            "summary": info["summary"],
            "stats": stats,
            "tables": [],
            "columns": info["columns"],
            **details,
        }
    else:
        unsupported_result()
    return {"summary": info["summary"], "stats": stats, "tables": tables, **selection}
