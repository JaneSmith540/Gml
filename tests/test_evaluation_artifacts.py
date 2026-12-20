"""检查写到磁盘的表和评估指标是否与本次运行一致。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl
from polars.testing import assert_frame_equal

from package.runtime.artifacts import save_artifacts
from package.shared._error import GmlError
from package.nodes.evaluate.execute import evaluate_table
from package.nodes.prepare.execute import prepare_table
from package.nodes.train.execute import fit_table


def read_json(folder, name):
    return json.loads((folder / name).read_text("utf-8"))


class EvaluationFilesTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.raw = pl.DataFrame({"x": range(20), "target": [0, 1] * 10})

    def test_standalone_table_keeps_order_and_leading_zeros(self):
        table = pl.DataFrame({"编号": ["007", "005"], "预测值": [0.25, 0.6]})
        folder = save_artifacts(table, directory=self.root)
        self.assertEqual(
            read_json(folder, "metadata.json")["files"], ["predictions.csv"]
        )
        rows = pl.read_csv(
            folder / "predictions.csv", schema_overrides={"编号": pl.String}
        )
        assert_frame_equal(rows, table)
        with self.assertRaises(GmlError) as caught:
            save_artifacts(table, directory=self.root, include_predictions=True)
        self.assertEqual(caught.exception.field, "include_predictions")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_oof_scores_match_the_written_rows(self):
        model = fit_table(self.raw, task="classification", oof_folds=5)
        folder = save_artifacts(model, directory=self.root, include_predictions=True)
        rows = pl.read_csv(folder / "predictions.csv")
        expected = evaluate_table(rows, task="classification")
        self.assertEqual(rows.height, 20)
        self.assertEqual(read_json(folder, "metrics.json"), expected.metrics)
        assert_frame_equal(
            pl.read_csv(folder / "fold_scores.csv"), expected.folds, check_dtypes=False
        )
        meta = read_json(folder, "metadata.json")
        self.assertEqual((meta["folds"], meta["prediction_rows"]), (5, 20))
        self.assertEqual(
            set(meta["files"]),
            {
                "model.joblib",
                "preprocessor.joblib",
                "predictions.csv",
                "metrics.json",
                "fold_scores.csv",
            },
        )

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_report_without_folds_or_defined_r2(self):
        table = pl.DataFrame({"实际值": [1.0, 1.0], "预测值": [1.0, 3.0]})
        report = evaluate_table(table, task="regression")
        folder = save_artifacts(report, directory=self.root)
        self.assertEqual(read_json(folder, "metadata.json")["files"], ["metrics.json"])
        self.assertIsNone(read_json(folder, "metrics.json")["r2"])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_no_metrics_without_labels(self):
        model = fit_table(prepare_table(self.raw, pl.DataFrame({"x": [21, 23]})))
        folder = save_artifacts(model, directory=self.root, include_predictions=True)
        self.assertEqual(pl.read_csv(folder / "predictions.csv").height, 2)
        self.assertFalse((folder / "metrics.json").exists())
        self.assertFalse((folder / "fold_scores.csv").exists())

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_failed_predictions_leave_no_partial_model(self):
        model = fit_table(self.raw, task="classification", oof_folds=11)
        with self.assertRaises(GmlError) as caught:
            save_artifacts(model, directory=self.root, include_predictions=True)
        self.assertEqual(caught.exception.field, "oof_folds")
        self.assertFalse(list(self.root.iterdir()))
        folder = save_artifacts(model, directory=self.root)
        self.assertTrue((folder / "model.joblib").is_file())
