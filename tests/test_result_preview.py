"""画布预览只传输当前页，模型对象和原始表留在运行环境中。"""

from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

import polars as pl

from package.nodes.evaluate.execute import Report
from package.nodes.prepare.execute import prepare_table
from package.nodes.split.execute import Split, split_table
from package.nodes.train.execute import fit_table
from package.runtime.preview import preview_result
from package.shared._error import GmlError


def preview(value, **page):
    result = preview_result(value, **page)
    return json.loads(json.dumps(result, allow_nan=False))


class ResultPreviewTests(unittest.TestCase):
    def test_table_page_preserves_large_ids_and_whole_table_statistics(self):
        frame = pl.DataFrame({"编号": [1, 2**60, 3], "值": [None, float("inf"), 1]})
        result = preview(frame, offset=1, limit=1)
        (table,) = result["tables"]
        self.assertEqual(table["key"], "table")
        self.assertEqual(table["total"], 3)
        self.assertEqual(table["profiles"][1]["nulls"], 1)
        self.assertEqual(table["rows"], [[str(2**60), "inf"]])
        self.assertEqual(frame.height, 3)

    def test_slice_pages_can_end_at_different_rows(self):
        frame = pl.DataFrame({"x": [1, 2, 3]})
        result = preview(Split(frame, frame.head(1)), offset=1, limit=1)
        first, second = result["tables"]
        self.assertEqual([first["key"], second["key"]], ["first", "second"])
        self.assertEqual(first["rows"], [[2]])
        self.assertEqual(second["rows"], [])
        self.assertEqual(second["total"], 1)

    def test_overall_metrics_do_not_change_with_fold_page(self):
        report = Report(
            "classification",
            {"accuracy": 0.75},
            pl.DataFrame({"折号": [1, 2], "accuracy": [1.0, 0.5]}),
        )
        result = preview(report, offset=1, limit=1)
        self.assertEqual(result["stats"], [{"label": "准确率", "value": 0.75}])
        (table,) = result["tables"]
        self.assertEqual(table["key"], "folds")
        self.assertEqual(table["columns"], ["折号", "准确率"])
        self.assertEqual(table["rows"], [[2, 0.5]])

    def test_report_without_folds_or_defined_r2(self):
        report = Report("regression", {"rmse": 1.0, "r2": None}, pl.DataFrame())
        view = preview(report)
        self.assertEqual(view["tables"], [])
        self.assertIsNone(view["stats"][1]["value"])

    def test_invalid_page_and_unsupported_result(self):
        for field, value in (
            ("offset", -1),
            ("offset", True),
            ("limit", 101),
            ("limit", 1.5),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(GmlError) as caught,
            ):
                preview_result(pl.DataFrame(), **{field: value})
            self.assertEqual(caught.exception.field, field)
        with self.assertRaises(GmlError) as caught:
            preview_result(object())
        self.assertEqual(caught.exception.code, "UNSUPPORTED_PREVIEW")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_feature_pages_and_model_summary_do_not_request_predictions(self):
        raw = pl.DataFrame({"x": range(12), "target": [0, 1] * 6})
        cut = split_table(raw, method="kfold", folds=3, fold=2, target="target")
        self.assertEqual([s["value"] for s in preview(cut)["stats"]], [2, 3])
        features = prepare_table(cut.first, cut.second)
        tables = preview(features, limit=2)["tables"]
        self.assertEqual([t["key"] for t in tables], ["train", "valid"])
        self.assertEqual([t["total"] for t in tables], [8, 4])
        self.assertEqual([len(t["rows"]) for t in tables], [2, 2])
        self.assertEqual(len(preview(prepare_table(cut.first))["tables"]), 1)
        result = fit_table(features, algorithm="tree")
        with patch("package.shared.training.predictions") as predict:
            model = preview(result)
            self.assertEqual(model, preview(result.fitted))
            self.assertEqual(model["tables"], [])
            rules = preview(features.rules)
            self.assertEqual(model["columns"], rules["columns"])
            self.assertEqual(model["columns"], ["x"])
            predict.assert_not_called()
        self.assertEqual(preview(result.predictions)["tables"][0]["total"], 12)
