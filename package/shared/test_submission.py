"""验证提交检查能指出数据位置，并且不使用模板中的占位预测。"""

import unittest

import polars as pl

from ._error import GmlError
from .rows import DataSlice
from .submission import check_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.data = DataSlice({"score": [0.0, 1.0], "id": ["007", "7"]})
        self.data.row_ids = pl.Series([11, 22])
        self.template = pl.DataFrame({"id": ["7", "007"], "score": [None, None]})

    def test_match_by_id_without_changing_inputs(self):
        result = check_submission(
            self.data, self.template, id_column="id", probability_columns=["score"]
        )
        self.assertEqual(result.columns, ["id", "score"])
        self.assertEqual(result.rows(), [("7", 1.0), ("007", 0.0)])
        self.assertEqual(result.row_ids.to_list(), [22, 11])
        self.assertEqual(self.data["id"].to_list(), ["007", "7"])
        self.assertEqual(self.template["score"].to_list(), [None, None])

    def test_no_id_preserves_row_order_and_uses_literal_column_names(self):
        data = pl.DataFrame({"*": [10, 20], "^x$": [30, 40]})
        template = pl.DataFrame({"^x$": [0, 0], "*": [0, 0]})
        self.assertEqual(check_submission(data, template).rows(), [(30, 10), (40, 20)])
        self.assertIs(check_submission(data), data)

    def test_invalid_values_locate_first_bad_data_row(self):
        for value in (None, "", "  ", " nAn ", "-Infinity", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(GmlError) as caught:
                first = "甲" if isinstance(value, str) else 1.0
                check_submission(pl.DataFrame({"结果": [first, value, value]}))
            self.assertEqual(caught.exception.port, "data")
            self.assertEqual(caught.exception.details, {"column": "结果", "row": 2})

    def test_probabilities_are_explicit(self):
        data = pl.DataFrame({"a": [0, 1], "b": [1.0, 1.1]})
        self.assertIs(check_submission(data, probability_columns="a"), data)
        with self.assertRaises(GmlError) as caught:
            check_submission(data, probability_columns="a， b")
        self.assertEqual(caught.exception.field, "probability_columns")
        self.assertEqual(caught.exception.details, {"column": "b", "row": 2})
        for names in (["id"], [None], ["无此列"], 0):
            with self.subTest(names=names), self.assertRaises(GmlError):
                check_submission(self.data, id_column="id", probability_columns=names)

    def test_duplicate_and_blank_ids_never_disclose_values(self):
        for value in ("内部编号", "  ", None):
            invalid = pl.DataFrame({"id": ["内部编号", value], "score": [0, 1]})
            for port in ("data", "template"):
                with (
                    self.subTest(port=port, value=value),
                    self.assertRaises(GmlError) as caught,
                ):
                    if port == "data":
                        check_submission(invalid, id_column="id")
                    else:
                        check_submission(self.data, invalid, id_column="id")
                error = caught.exception
                self.assertEqual((error.port, error.field), (port, "id_column"))
                self.assertEqual(error.details, {"column": "id", "row": 2})
                self.assertNotIn("内部编号", str(error.to_dict()))

    def test_same_count_different_ids(self):
        data = pl.DataFrame({"id": [7, 8], "score": [0, 1]})
        with self.assertRaisesRegex(GmlError, "前导零") as caught:
            check_submission(data, self.template, id_column="id")
        self.assertEqual(caught.exception.port, "template")
        self.assertEqual(caught.exception.details, {"column": "id", "row": 2})

    def test_invalid_tables_or_columns(self):
        for data in (None, self.data.head(0), self.data.select("id")):
            with self.assertRaises(GmlError):
                check_submission(data, id_column="id")
        with self.assertRaisesRegex(GmlError, "行"):
            check_submission(self.data, self.template.head(1))
        with self.assertRaisesRegex(GmlError, "缺少列.*多出列") as caught:
            check_submission(self.data, self.template.rename({"score": "预测值"}))
        self.assertEqual(
            caught.exception.details, {"missing": ["预测值"], "extra": ["score"]}
        )

    def test_id_type_and_literal_id_name(self):
        data = pl.DataFrame({"^id$": ["001", "002"], "^score$": [0.0, 1.0]})
        aligned = check_submission(data, data.reverse(), id_column="^id$")
        self.assertEqual(aligned.rows(), [("002", 1.0), ("001", 0.0)])
        data = pl.DataFrame({"id": pl.Series([1, 2], dtype=pl.Duration), "x": [1, 2]})
        with self.assertRaises(GmlError) as caught:
            check_submission(data, id_column="id")
        self.assertEqual(caught.exception.field, "id_column")
