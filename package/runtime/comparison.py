"""只读本次运行的评估结果，将同类任务的整体指标并排展示。"""

import polars as pl

from package.nodes.evaluate.definition import TYPE as EVALUATE
from package.nodes.evaluate.execute import Report
from package.nodes.predict.definition import TYPE as PREDICT
from package.nodes.split.execute import Split
from package.nodes.train.definition import TYPE as FIT
from package.shared.ml.tasks import (
    actual_label_column,
    predicted_label_column,
    quantile_column,
    task_label,
)
from package.shared.protocol.workflow import ref_id
from package.shared.training import TrainingResult


def _report_source(nodes, key):
    # 「预测验证集」透传预测表，可沿这条线找到训练拼图。自定义表保留原始出口。
    source = nodes[key]["inputs"]["data"]
    while nodes[ref_id(source)]["type"] == PREDICT:
        source = nodes[ref_id(source)]["inputs"]["data"]
    return source


def model_evaluations(graph, values):
    """只沿已生成的验证预测关联评估，不能按算法名猜测模型版本。"""
    nodes = graph["nodes"]
    reports = {}
    for key, value in values.items():
        if (
            not isinstance(value, Report)
            or key not in nodes
            or nodes[key]["type"] != EVALUATE
        ):
            continue
        model = ref_id(_report_source(nodes, key))
        if isinstance(values.get(model), TrainingResult):
            reports.setdefault(model, []).append(
                {
                    "name": nodes[key].get("name", key),
                    "metrics": [
                        {"label": value.metric(k).label, "value": v}
                        for k, v in value.metrics.items()
                    ],
                }
            )
    return reports


def _row(nodes, values, key, report):
    params = nodes[key].get("params", {})
    actual = params.get("actual", "实际值")
    source = _report_source(nodes, key)
    upstream = ref_id(source)
    value = values[upstream]
    model = estimator = validation = None
    target = actual
    if isinstance(value, TrainingResult) and nodes[upstream]["type"] == FIT:
        model = upstream
        estimator = value.model_id
        if actual == "实际值":
            target = value.prepared.target
        inputs = nodes[model]["inputs"]
        source = inputs["data"].removesuffix(".prepared")
        validation = inputs.get("other")
        # 不触发延迟预测，也不从模型推算样本数。
        frame = values.get(f"{model}.predictions", vars(value).get("predictions"))
    elif isinstance(value, Split):
        frame = value.first if source.endswith(".first") else value.second
    else:
        frame = values.get(source, value)

    actuals = [actual]
    predicted = params.get("predicted", "预测值")
    if report.quantiles:
        predicted = "、".join(quantile_column(q) for q in report.quantiles)
    if report.labels:
        # 只调整对比顺序，以便逐行核对同一批目标列的实际值。
        labels = sorted(report.labels)
        target = "、".join(labels)
        actuals = [actual_label_column(label) for label in labels]
        predicted = "、".join(predicted_label_column(label) for label in labels)

    samples = None
    count = None
    if isinstance(frame, pl.DataFrame) and all(name in frame for name in actuals):
        count = frame.height
        required = list(actuals)
        if report.task == "forecasting" or getattr(frame, "task", "") == "forecasting":
            # 同一目标在不同日期或不同序列上可以有相同的实际值。
            required.append(getattr(frame, "time_column", ""))
            if series := getattr(frame, "series_column", ""):
                required.append(series)
        if all(name and name in frame for name in required):
            names = [name for name in ("原行号", *required, "折号") if name in frame]
            samples = frame[list(dict.fromkeys(names))]
    row = {
        "report": key,
        "model": model,
        "estimator": estimator,
        "source": source,
        "target": target,
        "predicted": predicted,
        "count": count,
        "folds": report.folds.height,
        "metrics": report.metrics,
    }
    # 直接接入验证表时，训练来源相同也可能使用了不同的验证数据。
    return row, (source, validation, target), samples


def _group(nodes, values, reports):
    first = next(iter(reports.values()))
    label = task_label(first.task)
    if first.quantiles:
        label += f"（{'、'.join(map(str, first.quantiles))}）"
    if first.labels:
        label += f"（{'、'.join(first.labels)}）"
    metrics = []
    for key in first.metrics:
        spec = first.metric(key)
        metrics.append({"key": key, "label": spec.label, "minimize": spec.minimize})
    rows = []
    comparable = len(reports) > 1
    for key, report in reports.items():
        row, inputs, samples = _row(nodes, values, key, report)
        if not rows:
            first_inputs, baseline = inputs, samples
        elif comparable:
            # 样本数和折数相同，仍可能对应不同的行或分折方案。
            comparable = (
                inputs == first_inputs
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
        # 同一批分位数或目标列按集合分组，填写顺序不影响整体指标。
        group = (report.task, frozenset(report.quantiles), frozenset(report.labels))
        groups.setdefault(group, {})[key] = report
    return [_group(graph["nodes"], results, group) for group in groups.values()]
