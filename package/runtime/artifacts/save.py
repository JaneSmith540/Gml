"""每次保存生成一个独立目录，全部写完后才交给调用方。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import polars as pl

from package.nodes.evaluate.execute import Report, evaluate_table
from package.shared._error import artifacts as checks
from package.shared._error.export import check_frame, output_root
from package.shared.preprocessing import Prepared, Preprocessor
from package.shared.training import Fitted, TrainingResult

from .model import write_model


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_report(folder, report):
    _write_json(folder / "metrics.json", report.metrics)
    if report.folds.height:
        report.folds.write_csv(folder / "fold_scores.csv")
    return {"task": report.task, "folds": report.folds.height}


def _write_results(folder, value, include_predictions):
    if isinstance(value, Report):
        return _write_report(folder, value)
    if isinstance(value, pl.DataFrame):
        check_frame(value)
        value.write_csv(folder / "predictions.csv")
        return {"rows": value.height, "columns": value.columns}

    metadata = write_model(folder, value)
    if include_predictions:
        # 模型对应当前训练数据。折外指标来自各折验证行，直接用同一张预测表计算。
        table = value.predictions
        table.write_csv(folder / "predictions.csv")
        metadata["prediction_rows"] = table.height
        if "实际值" in table:
            metadata.update(
                _write_report(folder, evaluate_table(table, task=value.task))
            )
    return metadata


def save_artifacts(
    value: Fitted | TrainingResult | Prepared | Preprocessor | Report | pl.DataFrame,
    *,
    directory,
    include_predictions=False,
) -> Path:
    """保存当前结果。只有显式要求时才从训练结果生成预测表及相应的评估指标。"""
    checks.check_value(value, include_predictions, report_type=Report)
    root = output_root(directory, field="directory")
    result = root / f"gml-{uuid4().hex}"
    with checks.saving(), TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / "files"
        folder.mkdir()
        metadata = _write_results(folder, value, include_predictions)
        metadata["kind"] = type(value).__name__
        metadata["files"] = sorted(path.name for path in folder.iterdir())
        _write_json(folder / "metadata.json", metadata)
        folder.rename(result)
    return result
