"""按第一张表的行序拼接多张表，保留每个模型的预测列。"""

import polars as pl

from package.shared._error import merge as checks
from package.shared.rows import DataSlice


def _ids(table):
    if "原行号" in table:
        return table["原行号"]
    return getattr(table, "row_ids", None)


def _align(tables, align, warnings):
    keys = [_ids(table) for table in tables]
    if align == "position":
        known = [key for key in keys if key is not None]
        if any(not key.equals(known[0]) for key in known[1:]):
            warnings.append(
                "各表原行号不同，已按位置合并。请核对每行是否属于同一样本。"
            )
        return known[0] if known else None, tables
    if align == "auto" and all(key is None for key in keys):
        return None, tables

    for i, key in enumerate(keys):
        if key is None:
            keys[i] = pl.int_range(1, tables[i].height + 1, eager=True)
        else:
            checks.check_ids(key, i + 1)

    ids = keys[0]
    if align == "inner":
        shared = set(ids)
        for key in keys[1:]:
            shared.intersection_update(key)
        checks.require_overlap(len(shared))
        ids = ids.filter(pl.Series([v in shared for v in ids]))

    aligned = []
    for i, (table, key) in enumerate(zip(tables, keys), 1):
        if key.equals(ids):
            aligned.append(table)
            continue
        positions = {value: j for j, value in enumerate(key)}
        order = [positions.get(value) for value in ids]
        checks.check_match(order, i)
        aligned.append(table[order])
    return ids, aligned


def _target(table):
    target = getattr(table, "target", "")
    if target:
        return target
    if "实际值" in table and "预测值" in table:
        return "实际值"
    return "target" if "target" in table else ""


def merge_columns(tables: list[pl.DataFrame], *, align="auto") -> pl.DataFrame:
    """同一列真值只保留一次。不同模型的输出即使相同也各占一列。"""
    checks.check_tables(tables, align)
    warnings = []
    prediction_count = sum("预测值" in table for table in tables)
    if 0 < prediction_count < len(tables):
        warnings.append(
            "合并了预测表和其他数据表。请核对目标列和验证行，避免数据泄漏。"
        )
    ids, aligned = _align(tables, align, warnings)
    columns = {}
    if ids is not None and (align == "inner" or any("原行号" in t for t in tables)):
        columns["原行号"] = ids.alias("原行号")
    target, task = "", "auto"
    suffixes = {}
    for original, frame in zip(tables, aligned):
        label = _target(original)
        for col in frame.iter_columns():
            key = name = col.name
            if key in columns and key in {"原行号", "折号", label}:
                if columns[key].equals(col):
                    continue
                if key != "原行号":
                    warnings.append(
                        f"各表的「{key}」不同，已分别保留。请核对划分和目标列，避免数据泄漏。"
                    )
            number = suffixes.get(key, 1)
            while name in columns:
                number += 1
                name = f"{key} ({number})"
            suffixes[key] = number
            columns[name] = col.alias(name)
            if key == label and not target:
                target, task = name, getattr(original, "task", "auto")

    result = DataSlice(list(columns.values()))
    if ids is not None:
        result.row_ids = ids.clone()
    result.target, result.task = target, task
    result.warnings = list(dict.fromkeys(warnings))
    return result
