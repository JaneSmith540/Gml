"""前端与执行器共用同一份拼图声明，错误连线不触发上游计算。"""

import json
from pathlib import Path
import unittest
import warnings

from package.nodes.custom.definition import definition
from package.nodes.ports import port_catalog
from package.runtime.engine import run
from package.shared._error import GmlError, NodeError
from package.shared._error.node import check_connection
from package.shared.protocol.data import Data
from package.shared.protocol.model import Model
from package.shared.protocol.ports import Ports


class PortTests(unittest.TestCase):
    def test_model_and_prediction_outputs(self):
        catalog = json.loads(json.dumps(port_catalog()))
        fit = catalog["table.Fit@1"]
        self.assertEqual(fit["defaultOutput"], "fitted")
        table = Data("Table", modalities=("tabular",)).to_dict()
        model = Model("predict", role="estimator", state="ready").to_dict()
        self.assertEqual(fit["outputs"]["predictions"], table)
        self.assertEqual(fit["outputs"]["fitted"], model)
        self.assertEqual(catalog["object.Model@1"]["outputs"]["output"], model)
        self.assertEqual(catalog["object.Data@1"]["outputs"]["output"], table)
        self.assertEqual(
            catalog["table.Prepare@1"]["outputs"]["rules"],
            Model("transform", role="transformer", state="ready").to_dict(),
        )
        self.assertEqual(
            catalog["table.Infer@1"]["inputs"]["model"],
            [Model("predict", state="ready").to_dict()],
        )
        self.assertEqual(len(fit["inputs"]["data"]), 2)
        self.assertNotIn("defaultOutput", catalog["table.Split@1"])

    def test_shared_port_pairs(self):
        # 画布和 Python 读取同一个样例文件。通过拼图字面量解析真实的类型声明。
        cases = json.loads(
            Path(__file__).with_name("port_pairs.json").read_text("utf-8")
        )
        fields = {
            key: {"label": key, "type": value} for key, value in cases["types"].items()
        }
        piece = {
            "id": "Pairs",
            "version": 1,
            "label": "示例",
            "inputs": fields,
            "outputs": fields,
        }
        _, spec, _ = definition(f"PIECE = {piece!r}\ndef execute(): pass")
        ports = Ports.from_spec(spec)
        for source, target, allowed in cases["pairs"]:
            with self.subTest(source=source, target=target):
                self.assertIs(ports.accepts(target, ports.outputs[source]), allowed)

    def test_only_legacy_custom_outputs_may_omit_new_fields(self):
        ports = Ports.from_spec(
            {"inputs": {"model": "Fitted", "data": "Frame"}, "output": "Frame"}
        )
        for key, old, wrong in (
            ("data", Data("Table"), Data("Table", modalities=["text"])),
            ("model", Model("predict"), Model("predict", state="definition")),
        ):
            with self.subTest(key=key), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                with self.assertRaises(GmlError):
                    check_connection(ports, key, old, "src")
                for item in (old, Data("Any")):
                    check_connection(ports, key, item, "src", advisory=True, warn=True)
                self.assertFalse(seen)
                check_connection(ports, key, wrong, "src", advisory=True, warn=True)
                self.assertEqual(len(seen), 1)
                self.assertIn("将继续运行", str(seen[0].message))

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
