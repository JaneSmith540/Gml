"""按行比较单字和相邻双字的出现次数，分数不依赖同表的其他行。"""

from collections import Counter
from itertools import pairwise
from math import sqrt
from unicodedata import normalize

import polars as pl

from package.shared._error import similarity as checks
from package.shared.rows import changed_columns

from .definition import OUTPUT_COLUMNS


def _counts(value, name, row):
    text = " ".join(normalize("NFKC", value or "").casefold().split())
    checks.check_text(text, name, row)
    counts = Counter(text)
    counts.update(pairwise(text))
    return counts


def _scores(left, right):
    # 只计算每行的一对向量，避免生成所有行两两比较的矩阵。
    for row, (a, b) in enumerate(zip(left, right, strict=True), 1):
        x = _counts(a, left.name, row)
        y = _counts(b, right.name, row)
        dot = sum(n * y[key] for key, n in x.items())
        xx = sum(n * n for n in x.values())
        yy = sum(n * n for n in y.values())
        yield dot / sqrt(xx * yy)


def text_similarity(
    data: pl.DataFrame, *, left_column="", right_column="", threshold=0.8
) -> pl.DataFrame:
    """保留原列和行序，追加余弦相似度及达到阈值的判定。"""
    checks.check_inputs(data, left_column, right_column, threshold, OUTPUT_COLUMNS)
    score, match = OUTPUT_COLUMNS
    scores = pl.Series(
        score, _scores(data[left_column], data[right_column]), dtype=pl.Float64
    )
    return changed_columns(
        data, data.with_columns(scores, (scores >= threshold).alias(match))
    )
