"""只在算法拒绝缺失值时统计实际输入，避免把参数错误归到空值上。"""

from contextlib import contextmanager

from .base import GmlError


def require_complete(frame, algorithm, stage, *, origins=None):
    from ..table_preview import missing_counts

    counts = {}
    for name, count in missing_counts(frame).items():
        if not count:
            continue
        # 同一原列的独热编码共用缺失行，不能按编码列重复计数。
        key = origins.get(name, name) if origins else name
        counts[key] = max(counts.get(key, 0), count)
    if not counts:
        return
    columns = sorted(counts, key=counts.get, reverse=True)[:5]
    summary = "、".join(f"「{name}」{counts[name]} 个" for name in columns)
    if len(columns) < len(counts):
        summary += f"等 {len(counts)} 列"
    hint = {
        "训练": "请在「处理特征」的「按列设置」中选择填补方式，再重新训练。",
        "预测": "请补齐预测表中的缺失值，或修改「处理特征」的填补方式后重新训练。",
        "算法处理": "请在上游补齐这些列的缺失值，或将不需要的列加入「忽略的列」。",
    }[stage]
    raise GmlError(
        "MISSING_FEATURE_VALUES",
        f"{stage}时，{algorithm} 无法处理以下缺失值。{summary}。{hint}",
        port="data",
        details={
            "algorithm": algorithm,
            "stage": stage,
            "missingColumns": [
                {"name": name, "count": counts[name]} for name in columns
            ],
            "columnCount": len(counts),
            "hint": hint,
        },
    )


@contextmanager
def explain_missing(algorithm, frame, stage, *, prepared=None):
    try:
        yield
    except GmlError:
        raise
    except ValueError as exc:
        message = str(exc).lower()
        if "contains nan" in message or "does not accept missing values" in message:
            require_complete(
                frame,
                algorithm,
                stage,
                origins=getattr(prepared, "original_columns", None),
            )
        raise
