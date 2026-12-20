"""将导出失败定位到表格、文件名或调用方指定的输出目录。"""

from contextlib import contextmanager
from pathlib import Path

import polars as pl

from .base import GmlError
from .files import check_basename


def check_frame(data):
    if not isinstance(data, pl.DataFrame) or not data.width:
        raise GmlError("EXPECTED_TABLE", "请接入至少有一列的数据表。", port="data")
    for name, dtype in data.schema.items():
        if dtype.is_nested() or dtype in (pl.Binary, pl.Object):
            raise GmlError(
                "UNSUPPORTED_CSV_COLUMN",
                f"「{name}」列无法写入 CSV。请转换为普通列或先去掉这一列。",
                port="data",
                details={"column": name},
            )


def csv_name(filename):
    check_basename(filename, field="filename")
    if filename.endswith(".") or Path(filename).suffix.lower() not in ("", ".csv"):
        raise GmlError(
            "INVALID_CSV_NAME", "请将文件扩展名改为 .csv。", field="filename"
        )
    name = filename if Path(filename).suffix else filename + ".csv"
    if len(name.encode("utf-8")) > 255:
        raise GmlError(
            "INVALID_CSV_NAME", "文件名过长，请缩短后重试。", field="filename"
        )
    return name


def output_root(directory, *, field="output_directory"):
    if not directory:
        raise GmlError(
            "OUTPUT_REQUIRED", f"请在运行时用 {field} 指定输出目录。", field=field
        )
    try:
        path = Path(directory).resolve()
        if path.is_dir():
            return path
    except (TypeError, ValueError, RuntimeError, OSError) as exc:
        raise GmlError(
            "INVALID_OUTPUT", "无法访问输出目录，请检查目录和权限。", field=field
        ) from exc
    raise GmlError("INVALID_OUTPUT", "请指定一个已存在的输出目录。", field=field)


@contextmanager
def writing(name):
    try:
        yield
    except FileExistsError as exc:
        raise GmlError(
            "OUTPUT_EXISTS",
            f"「{name}」已存在。请更换文件名，原文件已保留。",
            field="filename",
        ) from exc
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise GmlError(
            "CSV_WRITE_FAILED",
            "无法写入 CSV。请检查目录写入权限、可用空间和表格内容。",
            field="output_directory",
        ) from exc
