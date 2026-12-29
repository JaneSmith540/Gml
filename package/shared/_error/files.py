"""检查本地表格的文件名、目录和列，把读表失败转换为可操作的提示。"""

from contextlib import contextmanager
import csv
from io import TextIOWrapper
from math import isfinite
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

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
    if Path(file).suffix.lower() not in {".csv", ".tsv", ".parquet", ".jsonl", ".zip"}:
        raise GmlError(
            "UNSUPPORTED_FILE_TYPE",
            "无法从文件名识别表格格式。请选择 CSV、TSV、Parquet、JSONL 文件或图片 ZIP。",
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


@contextmanager
def open_image_zip(stream):
    try:
        with ZipFile(stream) as archive:
            yield archive
    except GmlError:
        raise
    except (BadZipFile, EOFError, OSError, RuntimeError, ValueError, zlib.error) as exc:
        raise GmlError(
            "INVALID_IMAGE_ZIP",
            "无法读取图片 ZIP。请检查压缩包是否完整，或重新打包。",
            field="file",
        ) from exc


def check_images(entries):
    if not entries:
        raise GmlError(
            "NO_IMAGES",
            "ZIP 中没有找到 JPEG 或 PNG 图片。请检查文件格式。",
            field="file",
        )
    if (
        len(entries) > 10000
        or sum(info.file_size for _, info in entries) > 128 * 1024**2
    ):
        raise GmlError(
            "IMAGES_TOO_LARGE",
            "请分批读取，每批最多 10000 张图片，解压后合计不超过 128 MiB。",
            field="file",
        )
    if len({bool(path.parent.name) for path, _ in entries}) > 1:
        raise GmlError(
            "MIXED_IMAGE_LABELS",
            "请把图片全部按类别分文件夹，或全部放在 ZIP 根目录。",
            field="file",
        )
    for path, info in entries:
        if path.is_absolute() or PureWindowsPath(path).drive or ".." in path.parts:
            raise GmlError(
                "INVALID_IMAGE_NAME",
                "请使用 ZIP 内的相对路径，不能包含上级目录。",
                field="file",
            )
        if info.file_size > 16 * 1024**2:
            raise GmlError(
                "IMAGE_TOO_LARGE",
                f"「{path}」超过 16 MiB，请缩小图片后再试。",
                field="file",
            )
        _check_zip_entry(info)


def _check_zip_entry(info):
    if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED) or info.flag_bits & 1:
        raise GmlError(
            "UNSUPPORTED_IMAGE_ZIP",
            "请使用不加密的 ZIP，压缩方式选择存储或 Deflate。",
            field="file",
        )


def check_image_csv(filename, infos):
    if len(infos) != 1 or infos[0].file_size > 4 * 1024**2:
        raise GmlError(
            "INVALID_IMAGE_TEXT_FILE"
            if filename == "texts.csv"
            else "INVALID_IMAGE_LABEL_FILE",
            f"请在 ZIP 根目录只放一份 {filename}，大小不超过 4 MiB。",
            field="file",
        )
    _check_zip_entry(infos[0])


def image_values(stream, names, filename, column):
    """按 ZIP 内的相对路径核对每张图片的数值标签或文本。"""
    code = "INVALID_IMAGE_TEXTS" if filename == "texts.csv" else "INVALID_IMAGE_TARGETS"

    def invalid(message):
        raise GmlError(code, f"请检查 {filename}。{message}", field="file")

    missing = set(names)
    if len(missing) != len(names):
        invalid("ZIP 中存在同名图片，请为每张图片使用不同的文件名。")
    values = {}
    try:
        with TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
            rows = csv.reader(text, strict=True)
            if next(rows, None) != ["文件名", column]:
                invalid(f"首行应为「文件名,{column}」。")
            for row in rows:
                if not row:
                    continue
                if len(row) != 2:
                    invalid(
                        f"第 {rows.line_num} 行应包含「文件名」和「{column}」两列。"
                    )
                name, value = row
                if name in values:
                    invalid(f"「{name}」重复出现，请只保留一行。")
                if name not in missing:
                    invalid(f"ZIP 中找不到「{name}」，请核对相对路径和扩展名。")
                if column == "文本":
                    if not value.strip():
                        invalid(f"「{name}」的文本不能为空，请填写图片对应的文本。")
                else:
                    try:
                        value = float(value)
                    except ValueError:
                        value = float("nan")
                    if not isfinite(value):
                        invalid(f"「{name}」的目标值必须是有限数值。")
                values[name] = value
                missing.remove(name)
    except (UnicodeError, csv.Error) as exc:
        raise GmlError(
            code,
            f"请将 {filename} 保存为 UTF-8 编码的 CSV 文件。",
            field="file",
        ) from exc
    if missing:
        invalid(f"缺少「{min(missing)}」的{column}，请为每张图片填写一行。")
    return values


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
