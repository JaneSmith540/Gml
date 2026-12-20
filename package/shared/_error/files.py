"""检查本地表格的文件名、目录和列，把读表失败转换为可操作的提示。"""

from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

from polars.exceptions import PolarsError

from .base import GmlError


def check_basename(file: str, *, field: str) -> None:
    if file is None or (isinstance(file, str) and not file):
        message = "请先选择本地数据文件。" if field == "file" else "请填写导出文件名。"
        raise GmlError("FILE_REQUIRED", message, field=field)
    if not isinstance(file, str):
        raise GmlError(
            "INVALID_FILE_NAME", "文件名需要是文本，例如「样本.csv」。", field=field
        )
    if any(char in file for char in "/\\:"):
        label = "数据目录" if field == "file" else "输出目录"
        raise GmlError(
            "FILE_PATH_IN_NAME",
            f"文件名中不能包含路径。请单独指定{label}，文件名只填最后一段，例如「样本.csv」。",
            field=field,
        )
    if not file.isprintable() or file.strip() != file:
        raise GmlError(
            "INVALID_FILE_NAME",
            "请去掉文件名首尾的空格、换行和不可见字符。",
            field=field,
        )
    if (
        file.startswith(".")
        or PureWindowsPath(file).is_reserved()
        or any(c in file for c in '*?"<>|')
    ):
        raise GmlError(
            "INVALID_FILE_NAME",
            "请更换文件名，避开开头的点、系统保留名称和特殊符号。",
            field=field,
        )


def check_table_name(file: str) -> None:
    check_basename(file, field="file")
    if Path(file).suffix.lower() not in {".csv", ".tsv", ".parquet", ".jsonl"}:
        raise GmlError(
            "UNSUPPORTED_FILE_TYPE",
            "无法从文件名识别表格格式。请选择 CSV、TSV、Parquet 或 JSONL 文件。",
            field="file",
        )


def _checked_path(directory, file: str) -> Path:
    if not directory:
        raise GmlError(
            "DIRECTORY_REQUIRED", "请在运行工作流时指定数据目录。", field="directory"
        )
    try:
        root = Path(directory).resolve()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise GmlError(
            "INVALID_DIRECTORY", "无法识别数据目录，请重新指定目录。", field="directory"
        ) from exc
    if not root.is_dir():
        raise GmlError(
            "INVALID_DIRECTORY",
            "找不到数据目录，请检查目录是否存在。",
            field="directory",
        )
    path = root / file
    if path.is_symlink() or path.resolve().parent != root:
        raise GmlError(
            "FILE_LINK", "请重新选择数据目录中的原始文件，不能使用链接。", field="file"
        )
    if not path.is_file():
        raise GmlError(
            "FILE_NOT_FOUND",
            f"数据目录中找不到「{file}」。请核对文件名或重新选择文件。",
            field="file",
        )
    if not path.stat().st_size:
        raise GmlError(
            "EMPTY_FILE",
            f"文件「{file}」是空的。请选择包含数据行的表格。",
            field="file",
        )
    return path


@contextmanager
def open_table(directory, file: str):
    """只打开指定目录中的普通文件，原始异常留给开发者排查。"""
    check_table_name(file)
    try:
        path = _checked_path(directory, file)
        with path.open("rb") as stream:
            yield stream
    except PermissionError as exc:
        raise GmlError(
            "FILE_PERMISSION",
            f"没有权限读取「{file}」。请检查文件和数据目录的读取权限。",
            field="file",
        ) from exc
    except OSError as exc:
        raise GmlError(
            "FILE_READ_FAILED",
            f"无法读取「{file}」。请检查文件是否仍在数据目录中。",
            field="file",
        ) from exc
    except (PolarsError, UnicodeError) as exc:
        raise GmlError(
            "TABLE_PARSE_FAILED",
            f"无法解析表格「{file}」。请核对文件格式和列类型，文本文件请使用 UTF-8 编码。",
            field="file",
        ) from exc


def text_column_names(text_columns, suffix: str) -> list[str]:
    if not isinstance(text_columns, str):
        raise GmlError(
            "INVALID_TEXT_COLUMNS",
            "请用逗号分隔按文本读取的列名。",
            field="text_columns",
        )
    names = [s.strip() for s in text_columns.replace("，", ",").split(",") if s.strip()]
    if names and suffix not in {".csv", ".tsv"}:
        raise GmlError(
            "TEXT_COLUMNS_UNSUPPORTED",
            "只有 CSV 和 TSV 支持指定文本列。请清空「按文本读取的列」。",
            field="text_columns",
        )
    return names


def check_columns(requested, available) -> None:
    missing = [name for name in requested if name not in available]
    if missing:
        raise GmlError(
            "MISSING_COLUMNS",
            f"表格中找不到列「{'」、「'.join(missing)}」。请对照表头修改列名。",
            field="text_columns",
            details={"missing": missing},
        )


def check_shape(file: str, shape: tuple[int, int]) -> None:
    if 0 in shape:
        raise GmlError(
            "EMPTY_TABLE",
            f"表格「{file}」没有可用数据。请检查表头和数据行。",
            field="file",
        )
