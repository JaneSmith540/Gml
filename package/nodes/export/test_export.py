"""导出保留整张表，不覆盖已存在的文件。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.shared._error import GmlError

from .definition import SPEC
from .execute import export_table
from .preview import preview


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = pl.DataFrame(
            {"编号": ["001", "002"], "内容": ["中,文", '含"引号\n和换行']}
        )

    def test_export_round_trip_is_not_limited_to_preview(self):
        self.assertFalse(SPEC["cache"])
        result = export_table(self.data, output_directory=self.root, filename="结果")
        self.assertEqual(len(preview(result, limit=1)["rows"]), 1)
        actual = pl.read_csv(
            self.root / "结果.csv", schema_overrides={"编号": pl.String}
        )
        assert_frame_equal(actual, self.data)
        assert_frame_equal(result, self.data)

    def test_existing_file_is_not_replaced(self):
        filename = self.root / "data.csv"
        filename.write_bytes(b"before")
        with self.assertRaises(GmlError) as caught:
            export_table(self.data, output_directory=self.root)
        self.assertEqual(caught.exception.code, "OUTPUT_EXISTS")
        self.assertEqual(filename.read_bytes(), b"before")
        self.assertEqual(list(self.root.iterdir()), [filename])

    def test_partial_output_is_discarded(self):
        def fail(path):
            path.write_bytes(b"partial")
            raise OSError("测试写入中断")

        with (
            patch.object(pl.DataFrame, "write_csv", side_effect=fail),
            self.assertRaises(GmlError) as caught,
        ):
            export_table(self.data, output_directory=self.root)
        self.assertEqual(caught.exception.code, "CSV_WRITE_FAILED")
        self.assertFalse(list(self.root.iterdir()))

    def test_names_directories_and_unsupported_columns(self):
        for name in (
            "",
            "../表.csv",
            r"a\表.csv",
            "CON.csv",
            ".csv",
            "a.",
            "a.xlsx",
            "分" * 90,
        ):
            with self.subTest(name=name), self.assertRaises(GmlError) as caught:
                export_table(self.data, output_directory=self.root, filename=name)
            self.assertEqual(caught.exception.field, "filename")
        for directory in (None, self.root / "缺失"):
            with self.assertRaises(GmlError) as caught:
                export_table(self.data, output_directory=directory)
            self.assertEqual(caught.exception.field, "output_directory")
        for data in (42, pl.DataFrame(), pl.DataFrame({"向量": [[1, 2]]})):
            with self.assertRaises(GmlError) as caught:
                export_table(data, output_directory=self.root)
            self.assertEqual(caught.exception.port, "data")
        self.assertFalse(list(self.root.iterdir()))
