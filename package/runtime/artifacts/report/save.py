"""保存已经算好的指标，不读取预测表。"""

from pathlib import Path

from package.nodes.evaluate.execute import Report
from package.shared._error.artifacts import require_type
from package.shared._error.prepare import check_labels
from package.shared.ml.tasks import MULTI_TARGET_TASKS

from ..storage import store, write_json


def save_report(report: Report, *, directory) -> Path:
    """保存整体指标。有分折结果时另存每折的指标。"""
    require_type(report, Report, "评估结果")

    def write(folder):
        write_json(folder / "metrics.json", report.metrics)
        if report.folds.height:
            report.folds.write_parquet(folder / "fold_scores.parquet")
        metadata = {"task": report.task, "folds": report.folds.height}
        if report.quantiles:
            metadata["quantiles"] = report.quantiles
        if report.task in MULTI_TARGET_TASKS:
            check_labels(report.labels, field="value")
            metadata["labels"] = report.labels
        return metadata

    return store(directory, "Report", write)
