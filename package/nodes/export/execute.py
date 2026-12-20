"""先在导出目录内写完临时文件，成功后再发布，保留已有文件。"""

import os
from tempfile import TemporaryDirectory
from pathlib import Path

import polars as pl

from package.shared._error import export as checks


def export_table(
    data: pl.DataFrame, *, filename="data.csv", output_directory=None
) -> pl.DataFrame:
    """写入整张表，返回和文件内容对应的数据表。"""
    checks.check_frame(data)
    name = checks.csv_name(filename)
    root = checks.output_root(output_directory)
    with checks.writing(name), TemporaryDirectory(dir=root) as staging:
        source = Path(staging) / "table.csv"
        data.write_csv(source)
        # Windows 的 rename 在目标已存在时失败。其他平台用硬链接避免替换目标。
        if os.name == "nt":
            source.rename(root / name)
        else:
            os.link(source, root / name)
    return data
