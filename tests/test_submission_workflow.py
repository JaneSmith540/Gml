"""模板对齐与数值自检必须在导出文件之前完成。"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import run
from package.shared._error import NodeError


class SubmissionWorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "输出"
        self.out.mkdir()
        self.data = self.root / "结果.csv"
        self.template = self.root / "模板.csv"
        self.data.write_text("score,id\n0.2,001\n0.8,002\n", encoding="utf-8")
        self.template.write_text("id,score\n002,\n001,\n", encoding="utf-8")
        self.nodes = {
            key: {
                "type": "dataset.File@1",
                "params": {"file": path.name, "text_columns": "id"},
            }
            for key, path in (("pred", self.data), ("sample", self.template))
        }
        self.save = {
            "type": "table.Export@1",
            "inputs": {"data": "pred", "template": "sample"},
            "params": {
                "filename": "submission.csv",
                "id_column": "id",
                "probability_columns": ["score"],
            },
        }
        self.nodes["export"] = self.save

    def export(self):
        return run(
            {"schemaVersion": 1, "nodes": self.nodes},
            target="export",
            directory=self.root,
            output_directory=self.out,
        )

    def test_file_and_output_follow_template_order(self):
        result = self.export()
        self.assertEqual(result.rows(), [("002", 0.8), ("001", 0.2)])
        with (self.out / "submission.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual(
                list(csv.reader(stream)),
                [["id", "score"], ["002", "0.8"], ["001", "0.2"]],
            )

    def test_bad_ids_or_probabilities_never_write_files(self):
        for second, code, port, row in (
            ("0.8,001", "DUPLICATE_ID", "data", 2),
            ("0.8,003", "SUBMISSION_ID_MISMATCH", "template", 1),
            ("1.1,002", "INVALID_SUBMISSION_VALUE", "data", 2),
        ):
            self.data.write_text(f"score,id\n0.2,001\n{second}\n", encoding="utf-8")
            with self.subTest(code=code), self.assertRaises(NodeError) as caught:
                self.export()
            error = caught.exception
            self.assertEqual(
                (error.code, error.port, error.node_id), (code, port, "export")
            )
            self.assertEqual(error.details["row"], row)
            self.assertFalse(list(self.out.iterdir()))

    def test_plain_export_allows_missing_values_but_checking_rejects_them(self):
        self.data.write_text("score,id\n0.2,001\n,002\n", encoding="utf-8")
        self.save["params"] = {"filename": "plain.csv"}
        with self.assertRaises(NodeError) as caught:
            self.export()
        self.assertEqual(caught.exception.details, {"column": "score", "row": 2})
        del self.save["inputs"]["template"]
        self.save["params"]["probability_columns"] = "score"
        with self.assertRaises(NodeError):
            self.export()
        del self.save["params"]["probability_columns"]
        self.assertEqual(self.export()["score"].null_count(), 1)
        self.assertTrue((self.out / "plain.csv").exists())
