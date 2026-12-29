"""用临时文件验证本地表格拼图。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError

from .definition import SPEC, TYPE
from .execute import image_columns, read_table
from .preview import preview, summary


class FileTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def read(self, file, **options):
        return read_table(directory=self.root, file=file, **options)

    def test_definition_keeps_directory_out_of_workflow(self):
        self.assertEqual(TYPE, "dataset.File@1")
        self.assertEqual(json.loads(json.dumps(SPEC)), SPEC)
        self.assertEqual(SPEC["inputs"], {})
        self.assertEqual(SPEC["output"], "Frame")
        self.assertEqual(set(SPEC["params"]), {"file", "text_columns"})
        with self.assertRaisesRegex(ValueError, "选择本地数据文件"):
            read_table(**{k: v["default"] for k, v in SPEC["params"].items()})
        with self.assertRaisesRegex(ValueError, "指定数据目录"):
            read_table(file="数据.csv")

    def test_csv_and_tsv_preserve_selected_columns_only(self):
        text = (
            "编号,网点 代码,金额\n0007,008,8.25\nNA,null,NA\n"
            'N/A,"NA",N/A\nnull,003,null\nNaN,002,NaN\n,,\n'
        )
        for name, separator in (("数据.csv", ","), ("数据.TSV", "\t")):
            with self.subTest(name=name):
                (self.root / name).write_text(
                    text.replace(",", separator), encoding="utf-8"
                )
                auto = self.read(name)
                self.assertEqual(auto.row(0), (7, 8, 8.25))
                table = self.read(name, text_columns="网点 代码，编号, 编号")
                self.assertEqual(table.columns, auto.columns)
                self.assertEqual(
                    table["编号"].to_list(), ["0007", "NA", "N/A", "null", "NaN", None]
                )
                self.assertEqual(
                    table["网点 代码"].to_list(),
                    ["008", "null", "NA", "003", "002", None],
                )
                self.assertEqual(
                    table["金额"].to_list(), [8.25, None, None, None, None, None]
                )

    def test_long_ids_and_literal_brackets(self):
        number = "000123456789012345678901234567890"
        name = "来源[1].csv"
        (self.root / name).write_text(f"编号\n{number}\n", encoding="utf-8")
        (self.root / "来源1.csv").write_text("编号\n002\n", encoding="utf-8")
        self.assertEqual(self.read(name, text_columns="编号").item(), number)

    def test_parquet_and_jsonl_keep_schema_and_order(self):
        frame = pl.DataFrame({"编号": ["0007", "NA"], "金额": [17, None]})
        for name, write in (
            ("样本.parquet", frame.write_parquet),
            ("样本.jsonl", frame.write_ndjson),
        ):
            with self.subTest(name=name):
                write(self.root / name)
                assert_frame_equal(self.read(name), frame)
                with self.assertRaisesRegex(ValueError, "CSV.*TSV"):
                    self.read(name, text_columns="编号")

    def test_image_zip_uses_parent_labels_and_does_not_extract(self):
        path = self.root / "图片.ZIP"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("训练/猫/b.JPG", b"cat")
            archive.writestr("训练/狗/a.png", b"dog")
            archive.writestr("说明.txt", b"")
            archive.writestr("__MACOSX/猫/abc.jpg", b"")
            archive.writestr("训练/.隐藏/a.png", b"")
        with path.open("rb") as stream, patch.object(ZipFile, "open") as opened:
            self.assertEqual(image_columns(stream), ["文件名", "图片", "类别"])
            opened.assert_not_called()
        table = self.read(path.name)
        self.assertEqual(table["图片"].dtype, pl.Binary)
        self.assertEqual(
            table.rows(),
            [("训练/狗/a.png", b"dog", "狗"), ("训练/猫/b.JPG", b"cat", "猫")],
        )
        self.assertEqual(list(self.root.iterdir()), [path])
        with ZipFile(path, "w") as archive:
            archive.writestr("新图.jpeg", b"new")
        self.assertEqual(self.read(path.name).columns, ["文件名", "图片"])

    def test_image_zip_aligns_text_by_relative_path(self):
        path = self.root / "图文.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("包/01.png", b"bag")
            archive.writestr("鞋/01.png", b"shoe")
            archive.writestr(
                "texts.csv",
                '\ufeff文件名,文本\n鞋/01.png,"防水,透气"\n包/01.png,单肩\n',
            )
        with path.open("rb") as stream, patch.object(ZipFile, "open") as opened:
            self.assertEqual(image_columns(stream), ["文件名", "图片", "类别", "文本"])
            opened.assert_not_called()
        self.assertEqual(
            self.read(path.name).rows(),
            [
                ("包/01.png", b"bag", "包", "单肩"),
                ("鞋/01.png", b"shoe", "鞋", "防水,透气"),
            ],
        )
        with ZipFile(path, "w") as archive:
            archive.writestr("新图.jpeg", b"new")
            archive.writestr("texts.csv", "文件名,文本\n新图.jpeg,双肩\n")
        table = self.read(path.name)
        self.assertEqual(table.columns, ["文件名", "图片", "文本"])
        self.assertEqual(table.row(0), ("新图.jpeg", b"new", "双肩"))

    def test_image_zip_rejects_invalid_texts(self):
        path = self.root / "图文.zip"
        for csv, reason in (
            ("文件名,描述", "文件名,文本"),
            ("文件名,文本\n", "缺少"),
            ("文件名,文本\n鞋/a.png,防水\n鞋/a.png,透气", "重复"),
            ("文件名,文本\na.png,防水", "相对路径"),
            ("文件名,文本\n鞋/a.png,  ", "不能为空"),
        ):
            with ZipFile(path, "w") as archive:
                archive.writestr("鞋/a.png", b"a")
                archive.writestr("texts.csv", csv)
            with (
                self.subTest(csv=csv),
                self.assertRaisesRegex(GmlError, f"texts.csv.*{reason}"),
            ):
                self.read(path.name)

    def test_image_zip_aligns_numeric_targets_by_file_name(self):
        path = self.root / "训练.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("01.png", b"a")
            archive.writestr("02.jpg", b"b")
            archive.writestr(
                "labels.csv", "\ufeff文件名,目标值\n02.jpg,1.25\n01.png,-3\n"
            )
        with path.open("rb") as stream, patch.object(ZipFile, "open") as opened:
            self.assertEqual(image_columns(stream), ["文件名", "图片", "目标值"])
            opened.assert_not_called()
        self.assertEqual(
            self.read(path.name).rows(),
            [("01.png", b"a", -3.0), ("02.jpg", b"b", 1.25)],
        )

    def test_image_zip_aligns_text_and_prices_independently(self):
        path = self.root / "图文回归.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("a.png", b"a")
            archive.writestr("b.png", b"b")
            archive.writestr("c.png", b"c")
            archive.writestr("texts.csv", "文件名,文本\nb.png,鞋\nc.png,帽\na.png,包")
            archive.writestr(
                "labels.csv", "文件名,目标值\nc.png,20\na.png,30\nb.png,50"
            )
        table = self.read(path.name)
        self.assertEqual(table.columns, ["文件名", "图片", "目标值", "文本"])
        self.assertEqual(
            table.rows(),
            [
                ("a.png", b"a", 30.0, "包"),
                ("b.png", b"b", 50.0, "鞋"),
                ("c.png", b"c", 20.0, "帽"),
            ],
        )

    def test_image_zip_rejects_invalid_numeric_labels(self):
        path = self.root / "训练.zip"
        for text, reason in (
            ("", "缺少"),
            ("a.png,1\na.png,2", "重复"),
            ("b.png,3", "找不到"),
            ("a.png,", "有限数值"),
            ("a.png,未知", "有限数值"),
            ("a.png,NaN", "有限数值"),
            ("a.png,inf", "有限数值"),
        ):
            with ZipFile(path, "w") as archive:
                archive.writestr("a.png", b"a")
                archive.writestr("labels.csv", "文件名,目标值\n" + text)
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(GmlError, reason) as error,
            ):
                self.read(path.name)
            self.assertEqual(error.exception.field, "file")

    def test_image_zip_checks_paths_layout_and_sizes_before_reading(self):
        path = self.root / "图片.zip"
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(GmlError, "图片 ZIP"):
            self.read(path.name)
        with ZipFile(path, "w"):
            pass
        large = ZipInfo("a.jpg")
        large.file_size = 16 * 1024**2 + 1
        large_text = ZipInfo("texts.csv")
        large_text.file_size = 4 * 1024**2 + 1
        for entries, code in (
            ([], "NO_IMAGES"),
            ([ZipInfo("../外部.png")], "INVALID_IMAGE_NAME"),
            ([ZipInfo("a.png"), ZipInfo("猫/b.jpg")], "MIXED_IMAGE_LABELS"),
            ([large], "IMAGE_TOO_LARGE"),
            ([large] * 8, "IMAGES_TOO_LARGE"),
            ([ZipInfo("a.png"), large_text], "INVALID_IMAGE_TEXT_FILE"),
            (
                [ZipInfo("a.png"), ZipInfo("texts.csv"), ZipInfo("TEXTS.CSV")],
                "INVALID_IMAGE_TEXT_FILE",
            ),
        ):
            with (
                self.subTest(code=code),
                patch.object(ZipFile, "infolist", return_value=entries),
                self.assertRaises(GmlError) as error,
            ):
                self.read(path.name)
            self.assertEqual(
                (error.exception.code, error.exception.field), (code, "file")
            )

    def test_invalid_text_columns(self):
        (self.root / "数据.csv").write_text("编号,金额\n0007,8\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "未知列"):
            self.read("数据.csv", text_columns="编号,未知列")
        with self.assertRaisesRegex(ValueError, "逗号"):
            self.read("数据.csv", text_columns=["编号"])

    def test_only_a_single_file_in_the_data_directory_is_allowed(self):
        for file in (
            "../表.csv",
            r"..\表.csv",
            "/表.csv",
            r"C:\表.csv",
            "x.csv:表.csv",
            ".表.csv",
            "*.csv",
            "表.pkl",
            "表.csv\n",
            " 表.csv",
            "nul.csv",
            True,
        ):
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, "文件名"):
                self.read(file)
        with self.assertRaisesRegex(ValueError, "重新选择"):
            self.read("缺失.csv")

    def test_file_problems_explain_what_to_change(self):
        for name, code, hint in (
            ("", "FILE_REQUIRED", "选择本地数据文件"),
            ("目录/表.csv", "FILE_PATH_IN_NAME", "单独指定数据目录"),
            (" 表.csv", "INVALID_FILE_NAME", "空格"),
            ("表.xlsx", "UNSUPPORTED_FILE_TYPE", "CSV"),
            ("表.csv", "FILE_NOT_FOUND", "重新选择"),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(GmlError, hint) as caught:
                    self.read(name)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(caught.exception.field, "file")

    def test_bad_directory_is_distinct_from_missing_file(self):
        with self.assertRaises(GmlError) as caught:
            read_table(directory=self.root / "不存在", file="数据.csv")
        self.assertEqual(caught.exception.code, "INVALID_DIRECTORY")
        self.assertEqual(caught.exception.field, "directory")
        self.assertNotIn(str(self.root), str(caught.exception))

    def test_permission_error_keeps_technical_context_private(self):
        (self.root / "数据.csv").write_text("x\n1\n", encoding="utf-8")
        cause = PermissionError("底层路径信息")
        with (
            patch.object(Path, "open", side_effect=cause),
            self.assertRaises(GmlError) as caught,
        ):
            self.read("数据.csv")
        error = caught.exception
        self.assertEqual(error.code, "FILE_PERMISSION")
        self.assertIs(error.__cause__, cause)
        self.assertNotIn(str(cause), json.dumps(error.to_dict(), ensure_ascii=False))

    def test_links_cannot_redirect_a_read(self):
        target = self.root / "原表.csv"
        target.write_text("x\n1\n", encoding="utf-8")
        try:
            (self.root / "链接.csv").symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows 未授予创建链接的权限时，模拟文件带有链接标记。
            with patch.object(Path, "is_symlink", return_value=True):
                with self.assertRaisesRegex(ValueError, "重新选择"):
                    self.read("原表.csv")
            return
        with self.assertRaisesRegex(ValueError, "重新选择"):
            self.read("链接.csv")

    def test_empty_or_malformed_data(self):
        for name, raw in (
            ("空.csv", b""),
            ("表头.csv", b"x,y\n"),
            ("空对象.jsonl", b"{}"),
            ("损坏.parquet", b"invalid"),
            ("无效.jsonl", b'{"x":1}\ninvalid'),
            ("编码.csv", b"x\n\xff\n"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "表格"):
                (self.root / name).write_bytes(raw)
                self.read(name)

    def test_preview_is_paginated(self):
        (self.root / "数据.csv").write_text("x\n1\n2\n3\n", encoding="utf-8")
        table = self.read("数据.csv")
        page = preview(table, offset=1, limit=1)
        self.assertEqual(page["summary"], summary(table))
        self.assertEqual(page["columns"], ["x"])
        self.assertEqual(page["rows"], [[2]])
        self.assertEqual(page["total"], 3)
