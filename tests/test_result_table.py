"""保存与下载按当前折和表格取全部行，禁止按外部字段读取对象属性。"""

from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import polars as pl

from package.nodes.evaluate.execute import Report
from package.nodes.prepare.execute import prepare_table
from package.nodes.split.execute import split_table
from package.nodes.train.execute import fit_table
from package.runtime.artifacts import load_data, save_data
from package.runtime.preview import preview_result, result_table
from package.shared._error import GmlError
from package.shared.rows import DataSlice


class ResultTableTests(unittest.TestCase):
    def test_all_rows_and_values_are_preserved(self):
        raw = pl.DataFrame({"编号": range(100), "内容": ["长" * 3000] * 100})
        page = preview_result(raw, offset=25)["tables"][0]
        table = result_table(raw, table=page["key"])
        self.assertEqual(table.height, 100)
        self.assertEqual(table.row(0), (0, "长" * 3000))
        self.assertEqual(table.row(-1), (99, "长" * 3000))

    def test_prediction_rows_follow_the_selected_fold(self):
        data = DataSlice(
            {"折号": [1, 2, 1, 2], "实际值": [0, 1, 2, 1], "预测值": [0, 1, 1, 0]}
        )
        data.target, data.task = "实际值", "classification"
        data.row_ids = pl.Series("原行号", [11, 12, 19, 21])
        rows = result_table(data, table="table", fold=2)
        self.assertEqual(rows.rows(), [(2, 1, 1), (2, 1, 0)])
        self.assertEqual(rows.row_ids.to_list(), [12, 21])
        self.assertEqual((rows.target, rows.task), ("实际值", "classification"))
        self.assertEqual(result_table(data, table="table").height, 4)

    def test_report_table_matches_visible_headers(self):
        scores = pl.DataFrame({"折号": [1, 2], "accuracy": [1.0, 0.75]})
        report = Report("classification", {"accuracy": 0.875}, scores)
        table = result_table(report, table="folds", fold=2)
        self.assertEqual(table.columns, ["折号", "准确率"])
        self.assertEqual(table.rows(), [(2, 0.75)])
        self.assertEqual(report.folds.columns, ["折号", "accuracy"])
        self.assertEqual(result_table(report, table="folds").height, 2)

    def test_unknown_fields_and_invalid_folds(self):
        frame = pl.DataFrame({"预测值": [0, 1], "折号": [1, 2]})
        for key in (None, [], "__dict__", "rows", "first"):
            with self.subTest(key=key), self.assertRaises(GmlError) as caught:
                result_table(frame, table=key)
            self.assertEqual(caught.exception.field, "table")
        for fold in (True, 0, 3, "2"):
            with self.subTest(fold=fold), self.assertRaises(GmlError) as caught:
                result_table(frame, table="table", fold=fold)
            self.assertEqual(caught.exception.field, "fold")
        with self.assertRaises(GmlError):
            result_table(Report("classification", {}, pl.DataFrame()), table="folds")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_time_window_and_both_direct_outputs_keep_original_ids(self):
        raw = DataSlice({"x": range(16), "隐藏列": range(16), "标签": [0, 1] * 8})
        raw.row_ids = pl.Series("原行号", range(100, 116))
        split = split_table(
            raw,
            method="time_rolling_window",
            folds=3,
            fold=1,
            exclude="隐藏列",
            task="classification",
            target="标签",
        )
        for key, part, start in (
            ("first", split.first, 8),
            ("second", split.second, 12),
        ):
            expected = result_table(split, table=key, fold=3)
            actual = result_table(part, table="table", fold=3)
            self.assertEqual(actual.columns, ["x", "标签"])
            self.assertEqual(actual.rows(), expected.rows())
            self.assertEqual(actual["x"].to_list(), list(range(start, start + 4)))
            with TemporaryDirectory() as root:
                saved = load_data(save_data(actual, directory=root))
            self.assertEqual(
                saved.row_ids.to_list(), list(range(100 + start, 104 + start))
            )
            self.assertEqual((saved.target, saved.task), ("标签", "classification"))
        self.assertEqual(split.fold, 1)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_only_prepared_feature_tables_are_readable(self):
        raw = pl.DataFrame({"x": range(12), "target": [0, 1] * 6})
        split = split_table(raw, method="kfold", folds=3, target="target")
        prepared = prepare_table(split.first, split.second)
        for key, source in (("train", split.first), ("valid", split.second)):
            table = result_table(prepared, table=key)
            self.assertEqual(table.columns, ["x"])
            self.assertTrue(table.row_ids.equals(source.row_ids))
        trained = fit_table(prepared, algorithm="tree")
        with patch("package.shared.training.predictions") as predict:
            for value, key in (
                (trained, "predictions"),
                (trained.fitted, "table"),
                (prepared.rules, "train"),
                (prepared, "data"),
                (prepare_table(split.first), "valid"),
            ):
                with self.subTest(key=key), self.assertRaises(GmlError) as caught:
                    result_table(value, table=key)
                self.assertEqual(caught.exception.field, "table")
            predict.assert_not_called()
