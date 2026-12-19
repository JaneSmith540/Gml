"""从工作流 JSON 到两种数据源，再到同一块「取前几行」拼图。"""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.nodes.first_rows.preview import preview
from package.runtime.engine import run
from package.shared._error import NodeError
from package.shared.protocol.workflow import decode


class PreviewFlowTests(unittest.TestCase):
    def setUp(self):
        self.graph = decode("""
        {
          "schemaVersion": 1,
          "nodes": {
            "sample": {"type": "table.FirstRows@1", "inputs": {"data": "source"}, "params": {"count": 2}},
            "source": {"type": "dataset.File@1", "params": {"file": "表.csv", "text_columns": "编号"}},
            "other": {"type": "dataset.Sklearn@1", "params": {"dataset": "fetch_openml"}}
          }
        }
        """)
        self.nodes = self.graph["nodes"]

    def test_local_preview_ignores_unrelated_fetch(self):
        saved = json.dumps(self.graph)
        with TemporaryDirectory() as root:
            (Path(root) / "表.csv").write_text(
                "编号,分数\n0007,12\nNA,8\n0003,3\n", encoding="utf-8"
            )
            frame = run(self.graph, target="sample", directory=root)
            self.assertEqual(preview(frame)["rows"], [["0007", 12], ["NA", 8]])
            self.assertEqual(json.dumps(self.graph), saved)
            self.nodes["sample"]["params"]["count"] = 1
            self.assertEqual(run(self.graph, target="sample", directory=root).height, 1)
            self.assertEqual(run(self.graph, target="source", directory=root).height, 3)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_same_downstream_with_sklearn(self):
        self.nodes["source"] = {
            "type": "dataset.Sklearn@1",
            "params": {"dataset": "load_iris"},
        }
        frame = run(self.graph, target="sample")
        self.assertEqual(frame.shape, (2, 5))
        self.assertEqual(preview(frame)["rows"][0], [5.1, 3.5, 1.4, 0.2, 0])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_invalid_feature_count_identifies_upstream(self):
        self.nodes["source"] = {
            "type": "dataset.Sklearn@1",
            "params": {
                "dataset": "make_sparse_uncorrelated",
                "kwargs": {"n_features": 1},
            },
        }
        with self.assertRaisesRegex(NodeError, "source.*n_features") as caught:
            run(self.graph, target="sample")
        self.assertEqual(caught.exception.field, "kwargs.n_features")
        self.assertEqual(caught.exception.details, {"minimum": 4})

    def test_validation_before_reading(self):
        for change in (
            {"inputs": {}},
            {"inputs": {"data": ["source"]}},
            {"inputs": {"data": "source.unknown"}},
            {"inputs": {"missing": "source"}},
            {"params": {"count": 0}},
            {"type": "table.FirstRows@999"},
        ):
            with (
                self.subTest(change=change),
                patch("package.nodes.catalog.read_table") as read,
            ):
                before = self.nodes["sample"]
                self.nodes["sample"] = {**before, **change}
                with self.assertRaises(NodeError) as error:
                    run(self.graph, target="sample")
                self.assertEqual(error.exception.node_id, "sample")
                read.assert_not_called()
                self.nodes["sample"] = before

    def test_missing_columns_keep_source_and_parameter(self):
        with TemporaryDirectory() as root:
            (Path(root) / "表.csv").write_text("分数\n12\n", encoding="utf-8")
            with self.assertRaises(NodeError) as caught:
                run(self.graph, target="sample", directory=root)
        error = caught.exception
        payload = json.loads(json.dumps(error.to_dict(), allow_nan=False))
        self.assertEqual(payload["code"], "MISSING_COLUMNS")
        self.assertEqual(payload["severity"], "error")
        self.assertEqual(payload["nodeId"], "source")
        self.assertEqual(payload["field"], "text_columns")
        self.assertEqual(payload["details"], {"missing": ["编号"]})
        self.assertIn("编号", payload["message"])
        self.assertNotIn("port", payload)
        self.assertEqual(str(error).count("拼图「source」"), 1)

    def test_wiring_errors_identify_the_port(self):
        self.nodes["sample"]["inputs"] = {}
        with self.assertRaises(NodeError) as caught:
            run(self.graph, target="sample")
        error = caught.exception
        self.assertEqual(error.code, "MISSING_INPUT")
        self.assertEqual((error.node_id, error.port), ("sample", "data"))
        self.assertIn("连接上游拼图", str(error))

    def test_directory_is_controlled_by_the_caller(self):
        self.nodes["source"]["params"]["directory"] = "outside"
        with self.assertRaisesRegex(NodeError, "source.*directory"):
            run(self.graph, target="sample")

    def test_read_error_names_the_source(self):
        with (
            TemporaryDirectory() as root,
            self.assertRaisesRegex(NodeError, "source.*表.csv"),
        ):
            run(self.graph, target="sample", directory=root)
