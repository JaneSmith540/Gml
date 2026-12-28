"""只读本次运行的评估结果，将同类任务的整体指标并排展示。"""

import polars as pl

from package.nodes.evaluate.definition import TYPE as EVALUATE
from package.nodes.evaluate.execute import Report
from package.nodes.predict.definition import TYPE as PREDICT
from package.nodes.split.execute import Split
from package.nodes.train.definition import TYPE as FIT
from package.shared.ml.metrics import metric_spec
from package.shared.ml.tasks import quantile_column, task_label
from package.shared.protocol.workflow import ref_id
from package.shared.training import TrainingResult


def _row(nodes, values, key, report):
    params = nodes[key].get("params", {})
    actual = params.get("actual", "实际值")
    source = nodes[key]["inputs"]["data"]
    # 「预测验证集」透传预测表，可沿这条线找到训练拼图。自定义表保留原始出口。
    while nodes[ref_id(source)]["type"] == PREDICT:
        source = nodes[ref_id(source)]["inputs"]["data"]
    upstream = ref_id(source)
    value = values[upstream]
    model = estimator = None
    target = actual
    if isinstance(value, TrainingResult) and nodes[upstream]["type"] == FIT:
        model = upstream
        estimator = value.model_id
        if actual == "实际值":
            target = value.prepared.target
        source = nodes[model]["inputs"]["data"].removesuffix(".prepared")
        # 不触发延迟预测，也不从模型推算样本数。
        frame = values.get(f"{model}.predictions", vars(value).get("predictions"))
    elif isinstance(value, Split):
        frame = value.first if source.endswith(".first") else value.second
    else:
        frame = values.get(source, value)

    samples = None
    if isinstance(frame, pl.DataFrame):
        names = [name for name in ("原行号", actual, "折号") if name in frame.columns]
        samples = frame[list(dict.fromkeys(names))]
    predicted = params.get("predicted", "预测值")
    if report.quantiles:
        predicted = "、".join(quantile_column(q) for q in report.quantiles)
    row = {
        "report": key,
        "model": model,
        "estimator": estimator,
        "source": source,
        "target": target,
        "predicted": predicted,
        "count": samples.height if samples is not None else None,
        "folds": report.folds.height,
        "metrics": report.metrics,
    }
    return row, samples


def _group(nodes, values, reports):
    first = next(iter(reports.values()))
    label = task_label(first.task)
    if first.quantiles:
        label += f"（{'、'.join(map(str, first.quantiles))}）"
    metrics = []
    for key in first.metrics:
        spec = metric_spec(key, first.quantiles)
        metrics.append({"key": key, "label": spec.label, "minimize": spec.minimize})
    rows = []
    comparable = len(reports) > 1
    for key, report in reports.items():
        row, samples = _row(nodes, values, key, report)
        if not rows:
            baseline = samples
        elif comparable:
            # 样本数和折数相同，仍可能对应不同的行或分折方案。
            comparable = (
                row["source"] == rows[0]["source"]
                and row["target"] == rows[0]["target"]
                and baseline is not None
                and samples is not None
                and baseline.equals(samples)
            )
        rows.append(row)
    return {
        "task": first.task,
        "taskLabel": label,
        "comparable": comparable,
        "metrics": metrics,
        "rows": rows,
    }


def compare_reports(graph, results):
    """至少两份评估才显示对比。响应只含指标及来源，不发送样本值。"""
    # 只有评估拼图声明了对比所需的实际值、预测列和数据来源。
    reports = {
        k: v
        for k, v in results.items()
        if isinstance(v, Report) and graph["nodes"].get(k, {}).get("type") == EVALUATE
    }
    if len(reports) < 2:
        return None
    groups = {}
    for key, report in reports.items():
        # 分位等权，填写顺序不影响平均损失。不同分位数组合不能直接比较。
        group = (report.task, frozenset(report.quantiles))
        groups.setdefault(group, {})[key] = report
    return [_group(graph["nodes"], results, group) for group in groups.values()]
