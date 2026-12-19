"""从运行方指定的数据目录中读取单个文件。"""

from pathlib import Path

import polars as pl

from package.shared._error import files


def _read_delimited(stream, separator: str, columns: dict) -> pl.DataFrame:
    frame = pl.read_csv(
        stream,
        separator=separator,
        schema_overrides=columns or None,
        null_values=["NA", "N/A", "null", "NaN"],
        infer_schema_length=10000,
    )
    files.check_columns(columns, frame.columns)

    # 空值标记适用于所有列。只重读可能误判的编号列，保留 NA 等字面值。
    restore = [name for name in columns if frame[name].null_count()]
    if restore:
        stream.seek(0)
        original = pl.read_csv(
            stream, separator=separator, columns=restore, infer_schema=False
        )
        frame = frame.with_columns(*original.iter_columns())
    return frame


def read_table(*, file="", text_columns="", directory=None) -> pl.DataFrame:
    """CSV 和 TSV 可按列保留前导零和文本形式的空值标记。"""
    with files.open_table(directory, file) as stream:
        suffix = Path(file).suffix.lower()
        names = files.text_column_names(text_columns, suffix)
        if suffix == ".parquet":
            frame = pl.read_parquet(stream)
        elif suffix == ".jsonl":
            frame = pl.read_ndjson(stream, infer_schema_length=10000)
        else:
            columns = {name: pl.String for name in names}
            frame = _read_delimited(stream, "\t" if suffix == ".tsv" else ",", columns)

    files.check_shape(file, frame.shape)
    return frame
