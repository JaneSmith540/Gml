"""按标签名配对评估，工件和对比保留同一批标签。"""

from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.runtime.artifacts import load_data, load_report, save_data, save_report
from package.runtime.comparison import compare_reports
from package.shared._error import GmlError

from .definition import TYPE
from .execute import evaluate_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class MultilabelEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "实际_运动": [True, True, False],
                "实际_音乐": [1, 0, 0],
                "预测_音乐": [0, 1, 0],
                "概率_运动": [0.9, 0.8, 0.1],
                "预测_运动": [1.0, 1.0, 0.0],
                "折号": [1, 1, 2],
            }
        )
        self.data.task = "multilabel"
        self.data.labels = ("运动", "音乐")

    def test_score_all_rows_and_each_fold_including_empty_label_sets(self):
        report = evaluate_table(self.data)
        self.assertEqual(report.labels, self.data.labels)
        self.assertEqual(report.task, "multilabel")
        # 前两行各错一个标签，第三行两个标签都没有，且都预测正确。
        self.assertAlmostEqual(report.metrics["subset_accuracy"], 1 / 3)
        self.assertAlmostEqual(report.metrics["hamming_loss"], 1 / 3)
        self.assertAlmostEqual(report.metrics["f1_micro"], 2 / 3)
        self.assertEqual(report.metrics["f1_macro"], 0.5)
        self.assertEqual(report.folds["subset_accuracy"].to_list(), [0, 1])
        self.assertEqual(report.folds["f1_macro"].to_list(), [0.5, 0.0])
        page = preview(report)
        self.assertEqual(page["summary"], "整行准确率 33.33%")
        self.assertIn("微平均 F1", page["folds"]["columns"])
        json.dumps(page, allow_nan=False)

    def test_check_each_column_and_reject_single_column_overrides(self):
        with self.assertRaisesRegex(GmlError, "标签信息"):
            evaluate_table(self.data.clone(), task="multilabel")
        for key, column in (("actual", "实际_音乐"), ("predicted", "预测_音乐")):
            with self.assertRaisesRegex(GmlError, "默认列") as caught:
                evaluate_table(self.data, **{key: column})
            self.assertEqual(caught.exception.field, key)
        single = evaluate_table(
            self.data, task="classification", actual="实际_音乐", predicted="预测_音乐"
        )
        self.assertEqual(single.metrics["accuracy"], 1 / 3)
        self.data.replace_column(2, pl.Series("预测_音乐", [0.1, 1.0, 0.0]))
        with self.assertRaisesRegex(GmlError, "预测_音乐"):
            evaluate_table(self.data)
        self.data.drop_in_place("实际_运动")
        with self.assertRaisesRegex(GmlError, "实际_运动") as caught:
            evaluate_table(self.data)
        self.assertEqual(caught.exception.field, "actual")

    def test_save_and_reload_both_artifacts_with_their_labels(self):
        with TemporaryDirectory() as root:
            table = save_data(self.data, directory=root)
            data = load_data(table)
            self.assertEqual(data.labels, self.data.labels)
            expected = evaluate_table(self.data)
            folder = save_report(evaluate_table(data), directory=root)
            report = load_report(folder)
            self.assertEqual(report.labels, expected.labels)
            self.assertEqual(report.metrics, expected.metrics)
            assert_frame_equal(report.folds, expected.folds)
            for path, labels, load in (
                (table, ["运动", "购物"], load_data),
                (folder, ["运动", "运动"], load_report),
            ):
                meta = path / "metadata.json"
                values = json.loads(meta.read_text("utf-8"))
                values["labels"] = labels
                meta.write_text(json.dumps(values), encoding="utf-8")
                with self.assertRaises(GmlError) as caught:
                    load(path)
                self.assertEqual(caught.exception.field, "folder")

    def test_compare_matching_sets_regardless_of_order(self):
        first = evaluate_table(self.data)
        self.data.labels = ("音乐", "运动")
        other = self.data.rename({"实际_音乐": "实际_购物", "预测_音乐": "预测_购物"})
        other.task, other.labels = "multilabel", ("运动", "购物")
        nodes = {
            "data": {"type": "dataset.File@1"},
            "other": {"type": "dataset.File@1"},
        }
        for key in ("a", "b", "c"):
            nodes[key] = {
                "type": TYPE,
                "inputs": {"data": "other" if key == "c" else "data"},
            }
        results = {
            "data": self.data,
            "other": other,
            "a": first,
            "b": evaluate_table(self.data),
            "c": evaluate_table(other),
        }
        pair, single = compare_reports({"nodes": nodes}, results)
        self.assertTrue(pair["comparable"])
        self.assertFalse(single["comparable"])
        self.assertNotEqual(pair["taskLabel"], single["taskLabel"])
        self.assertEqual(pair["rows"][0]["count"], 3)
        self.assertEqual(pair["rows"][0]["target"], pair["rows"][1]["target"])
        self.assertEqual(
            [m["key"] for m in pair["metrics"] if m["minimize"]], ["hamming_loss"]
        )
