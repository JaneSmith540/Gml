"""检查写到磁盘的表和评估指标是否与本次运行一致。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.nodes.prepare.execute import prepare_table
from package.nodes.train.execute import fit_table
from package.runtime.artifacts import (
    load_data,
    load_model,
    load_report,
    save_data,
    save_model,
    save_report,
)
from package.shared._error import GmlError
from package.shared.rows import DataSlice


def read_json(folder, name):
    return json.loads((folder / name).read_text("utf-8"))


class EvaluationFilesTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name).resolve()
        self.raw = pl.DataFrame({"x": range(20), "target": [0, 1] * 10})

    def test_original_table_keeps_its_types_and_can_be_saved_without_sklearn(self):
        table = pl.DataFrame(
            {
                "编号": ["007", "NA", ""],
                "记录": [[1], [2, 3], None],
                "值": pl.Series([None, 2, 3], dtype=pl.Int16),
            }
        )
        folder = save_data(table, directory=self.root)
        assert_frame_equal(load_data(folder), table)
        with self.assertRaises(GmlError):
            save_model(table, directory=self.root)
        self.assertEqual(list(self.root.iterdir()), [folder])
        (folder / "data.parquet").write_bytes(b"bad")
        with self.assertRaises(GmlError) as caught:
            load_data(folder)
        self.assertEqual(caught.exception.code, "ARTIFACT_READ_FAILED")

    def test_slice_keeps_original_ids_without_carrying_the_other_rows(self):
        table = DataSlice({"原行号": [100, 200], "价格": [3.5, 2.0]})
        table.row_ids = pl.Series("原行号", [9, 2])
        table.target, table.task = "价格", "regression"
        table.fold_source = object()
        folder = save_data(table, directory=self.root)
        data = load_data(folder)
        assert_frame_equal(data, table)
        self.assertEqual(data.row_ids.to_list(), [9, 2])
        self.assertEqual((data.target, data.task), ("价格", "regression"))
        self.assertIsNone(data.fold_source)
        (folder / "row_ids.parquet").unlink()
        with self.assertRaises(GmlError):
            load_data(folder)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_text_fold_numbers_remain_distinct(self):
        rows = pl.DataFrame(
            {"实际值": [1.0, 2.0], "预测值": [1.0, 2.0], "折号": ["01", "1"]}
        )
        report = evaluate_table(rows, task="regression")
        folder = save_report(report, directory=self.root)
        assert_frame_equal(load_report(folder).folds, report.folds)

    def test_standalone_table_keeps_order_and_leading_zeros(self):
        table = pl.DataFrame({"编号": ["007", "005"], "预测值": [0.25, 0.6]})
        folder = save_data(table, directory=self.root)
        self.assertEqual(read_json(folder, "metadata.json")["files"], ["data.parquet"])
        assert_frame_equal(load_data(folder), table)
        with self.assertRaises(GmlError):
            load_report(folder)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_oof_scores_match_the_written_rows(self):
        model = fit_table(self.raw, task="classification", oof_folds=5)
        for value in (model, model.prepared):
            with self.assertRaises(GmlError):
                save_model(value, directory=self.root)
        fitted = save_model(model.fitted, directory=self.root)
        self.assertNotIn("predictions", vars(model))
        data = save_data(model.predictions, directory=self.root)
        report = evaluate_table(model.predictions, task=model.task)
        folder = save_report(report, directory=self.root)
        self.assertEqual(len({fitted, data, folder}), 3)
        self.assertEqual(set(self.root.iterdir()), {fitted, data, folder})

        rows = load_data(data)
        expected = evaluate_table(rows, task="classification")
        self.assertEqual(rows.height, 20)
        restored = load_report(folder)
        self.assertEqual(restored.task, model.task)
        self.assertEqual(restored.metrics, expected.metrics)
        assert_frame_equal(restored.folds, expected.folds)
        self.assertEqual(read_json(folder, "metrics.json"), expected.metrics)
        assert_frame_equal(
            pl.read_parquet(folder / "fold_scores.parquet"), expected.folds
        )
        meta = read_json(folder, "metadata.json")
        self.assertEqual(meta["folds"], 5)
        self.assertEqual(set(meta["files"]), {"metrics.json", "fold_scores.parquet"})
        for path, files in (
            (data, {"data.parquet"}),
            (fitted, {"model.joblib", "preprocessor.joblib"}),
            (folder, {"metrics.json", "fold_scores.parquet"}),
        ):
            self.assertEqual(
                {p.name for p in path.iterdir()}, files | {"metadata.json"}
            )

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_report_without_folds_or_defined_r2(self):
        table = pl.DataFrame({"实际值": [1.0, 1.0], "预测值": [1.0, 3.0]})
        report = evaluate_table(table, task="regression")
        folder = save_report(report, directory=self.root)
        self.assertEqual(read_json(folder, "metadata.json")["files"], ["metrics.json"])
        self.assertIsNone(read_json(folder, "metrics.json")["r2"])
        restored = load_report(folder)
        self.assertIsNone(restored.metrics["r2"])
        self.assertTrue(restored.folds.is_empty())

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_no_metrics_without_labels(self):
        model = fit_table(prepare_table(self.raw, pl.DataFrame({"x": [21, 23]})))
        folder = save_data(model.predictions, directory=self.root)
        result = load_data(folder)
        self.assertEqual(result.height, 2)
        self.assertNotIn("实际值", result.columns)
        self.assertEqual(
            {p.name for p in folder.iterdir()}, {"data.parquet", "metadata.json"}
        )

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_failed_predictions_do_not_block_saving_a_model(self):
        model = fit_table(self.raw, task="classification", oof_folds=11)
        with self.assertRaises(GmlError) as caught:
            _ = model.predictions
        self.assertEqual(caught.exception.field, "oof_folds")
        folder = save_model(model.fitted, directory=self.root)
        self.assertEqual(list(self.root.iterdir()), [folder])
        new = pl.DataFrame({"x": [21, 23]})
        assert_frame_equal(
            infer_table(new, load_model(folder)), infer_table(new, model)
        )
