"""从运行方指定的数据目录中读取单个文件。"""

from pathlib import Path, PureWindowsPath
import re

import polars as pl

EXTENSIONS = {".csv", ".tsv", ".parquet", ".jsonl"}


def _file_path(directory, file: str) -> Path:
    if not file:
        raise ValueError("请先选择本地数据文件")
    if (
        not isinstance(file, str)
        or not file.isprintable()
        or file != file.strip()
        or file.startswith(".")
        or re.search(r'[/\\:*?"<>|]', file)
        or PureWindowsPath(file).is_reserved()
        or Path(file).suffix.lower() not in EXTENSIONS
    ):
        raise ValueError("请选择 CSV、TSV、Parquet 或 JSONL 文件，文件名中不能包含路径")
    if not directory:
        raise ValueError("请在运行工作流时指定数据目录")
    root = Path(directory).resolve()
    path = root / file
    if path.is_symlink() or not path.is_file() or path.resolve().parent != root:
        raise ValueError(f"未找到可读取的文件「{file}」，请重新选择数据目录中的文件")
    if not path.stat().st_size:
        raise ValueError(f"文件「{file}」是空的，请选择包含数据行的表格")
    return path


def _read_delimited(stream, separator: str, columns: dict) -> pl.DataFrame:
    frame = pl.read_csv(
        stream,
        separator=separator,
        schema_overrides=columns or None,
        null_values=["NA", "N/A", "null", "NaN"],
        infer_schema_length=10000,
    )
    missing = [name for name in columns if name not in frame]
    if missing:
        raise ValueError("找不到指定的文本列，请核对列名 " + "、".join(missing))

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
    """从指定目录加载表格。CSV 和 TSV 可按列保留前导零和文本形式的空值标记。"""
    if not isinstance(text_columns, str):
        raise ValueError("请用逗号分隔按文本读取的列名")
    names = (name.strip() for name in text_columns.replace("，", ",").split(","))
    columns = {name: pl.String for name in names if name}
    try:
        path = _file_path(directory, file)
        suffix = path.suffix.lower()
        if columns and suffix not in {".csv", ".tsv"}:
            raise ValueError("只有 CSV 和 TSV 支持指定文本列，请清空「按文本读取的列」")
        with path.open("rb") as stream:
            if suffix == ".parquet":
                frame = pl.read_parquet(stream)
            elif suffix == ".jsonl":
                frame = pl.read_ndjson(stream, infer_schema_length=10000)
            else:
                frame = _read_delimited(
                    stream, "\t" if suffix == ".tsv" else ",", columns
                )
    except OSError as exc:
        raise ValueError(f"无法读取「{file}」，请检查数据目录和文件权限") from exc
    except (pl.exceptions.PolarsError, UnicodeError) as exc:
        raise ValueError(
            f"无法解析表格「{file}」，请检查格式、编码和各列的数据类型"
        ) from exc
    if not frame.height or not frame.width:
        raise ValueError(f"表格「{file}」没有可用数据，请检查表头和数据行")
    return frame
