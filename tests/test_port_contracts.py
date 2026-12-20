"""前端与执行器共用同一份拼图声明，错误连线不触发上游计算。"""

import json
import unittest

from package.nodes.ports import port_catalog
from package.runtime.engine import run
from package.shared._error import NodeError
from package.shared.protocol.data import Data
from package.shared.protocol.model import Model
from package.shared.protocol.ports import Ports


class PortTests(unittest.TestCase):
    def test_model_and_prediction_outputs(self):
        catalog = json.loads(json.dumps(port_catalog()))
        fit = catalog["table.Fit@1"]
        self.assertEqual(fit["defaultOutput"], "fitted")
        self.assertEqual(fit["outputs"]["predictions"], Data("Table").to_dict())
        self.assertEqual(fit["outputs"]["fitted"], Model("predict").to_dict())
        self.assertEqual(len(fit["inputs"]["data"]), 2)
        self.assertNotIn("defaultOutput", catalog["table.Split@1"])

    def test_custom_capabilities_and_data_formats(self):
        spec = {
            "inputs": {"model": Model("sample"), "data": Data("Image")},
            "output": Data("Table"),
        }
        ports = Ports.from_spec(spec)
        self.assertTrue(ports.accepts("model", Model("sample", "fit")))
        self.assertFalse(ports.accepts("model", Model("predict")))
        self.assertFalse(ports.accepts("data", Data("Table")))
        self.assertFalse(ports.accepts("missing", Data("Image")))

    def test_invalid_connections_fail_before_opening_a_file(self):
        for target, inputs, port in (
            ("table.Merge@1", {"tables": ["fit.predictions", "fit.fitted"]}, "tables"),
            ("table.Infer@1", {"data": "file", "model": "fit.predictions"}, "model"),
            ("table.Infer@1", {"data": "file", "model": "prep.rules"}, "model"),
            ("table.Fit@1", {"data": "fit"}, "data"),
        ):
            nodes = {
                "file": {"type": "dataset.File@1"},
                "prep": {"type": "table.Prepare@1", "inputs": {"data": "file"}},
                "fit": {"type": "table.Fit@1", "inputs": {"data": "file"}},
                "next": {"type": target, "inputs": inputs},
            }
            with self.subTest(inputs=inputs), self.assertRaises(NodeError) as caught:
                run({"schemaVersion": 1, "nodes": nodes}, target="next")
            error = caught.exception
            self.assertEqual(
                (error.node_id, error.port, error.code),
                ("next", port, "INCOMPATIBLE_PORT"),
            )
            self.assertIn("provided", error.details)
