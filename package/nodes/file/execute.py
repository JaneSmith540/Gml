"""从运行方指定的数据目录中读取单个文件。"""

from pathlib import Path, PurePosixPath

import polars as pl

from package.shared._error import files

_IMAGE_COLUMNS = {
    "labels.csv": ("目标值", pl.Float64),
    "texts.csv": ("文本", pl.String),
}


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


def _read_images(stream, *, schema_only=False):
    """只在内存中读取图片。列名提示只查看 ZIP 目录。"""
    with files.open_image_zip(stream) as archive:
        entries = []
        csv_files = {name: [] for name in _IMAGE_COLUMNS}
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename.replace("\\", "/"))
            name = path.as_posix().lower()
            if name in csv_files:
                csv_files[name].append(info)
                continue
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if any(
                part.startswith(".") and part != ".." or part == "__MACOSX"
                for part in path.parts
            ):
                continue
            entries.append((path, info))
        files.check_images(entries)
        schema = {"文件名": pl.String, "图片": pl.Binary}
        if entries[0][0].parent.name:
            schema["类别"] = pl.String
            del csv_files["labels.csv"]

        # 先按相对路径核对每份 CSV，再读取较大的图片内容。
        extra = []
        for filename, infos in csv_files.items():
            if not infos:
                continue
            files.check_image_csv(filename, infos)
            column, dtype = _IMAGE_COLUMNS[filename]
            schema[column] = dtype
            if not schema_only:
                with archive.open(infos[0]) as csv_stream:
                    names = [str(path) for path, _ in entries]
                    extra.append(
                        files.image_values(csv_stream, names, filename, column)
                    )
        if schema_only:
            return pl.DataFrame(schema=schema)

        rows = []
        for path, info in sorted(entries, key=lambda pair: str(pair[0])):
            with archive.open(info) as image:
                row = [str(path), image.read(info.file_size + 1)]
            if "类别" in schema:
                row.append(path.parent.name)
            row.extend(values[str(path)] for values in extra)
            rows.append(row)
        return pl.DataFrame(rows, schema=schema, orient="row")


def image_columns(stream):
    return _read_images(stream, schema_only=True).columns


def read_table(*, file="", text_columns="", directory=None) -> pl.DataFrame:
    """CSV 和 TSV 可按列保留前导零和文本形式的空值标记。"""
    with files.open_table(directory, file) as stream:
        suffix = Path(file).suffix.lower()
        names = files.text_column_names(text_columns, suffix)
        if suffix == ".zip":
            frame = _read_images(stream)
        elif suffix == ".parquet":
            frame = pl.read_parquet(stream)
        elif suffix == ".jsonl":
            frame = pl.read_ndjson(stream, infer_schema_length=10000)
        else:
            columns = {name: pl.String for name in names}
            frame = _read_delimited(stream, "\t" if suffix == ".tsv" else ",", columns)

    files.check_shape(file, frame.shape)
    return frame
