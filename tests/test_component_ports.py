"""仅验证不同训练入口的接线与组件生命周期，不加载模型库。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import polars as pl

from package.nodes.custom import use_pieces
from package.runtime.engine import WorkflowSession, run
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import NodeError
from package.shared.protocol.model import Model


def _component(role, provider="example"):
    return Model(role=role, state="definition", provider=provider)


def _source(output, value):
    return SimpleNamespace(
        spec={"inputs": {}, "output": output, "params": {}},
        execute=Mock(return_value=value),
    )


def _assemble(data, network, loss, optimizer):
    # 用普通对象代替权重。优化器必须绑定到本次创建的权重。
    weights = network()
    return SimpleNamespace(
        weights=weights, optimizer=optimizer(weights), loss=loss(data.item())
    )


class ComponentPortTests(unittest.TestCase):
    def setUp(self):
        inputs = {
            "data": "Frame",
            "network": _component("network"),
            "loss": _component("loss"),
            "optimizer": _component("optimizer"),
        }
        pieces = {
            "custom.Batch@1": _source("Frame", pl.DataFrame({"误差": [-2]})),
            "custom.Network@1": _source(_component("network"), object),
            "custom.Loss@1": _source(_component("loss"), abs),
            "custom.Optimizer@1": _source(
                _component("optimizer"),
                lambda weights: SimpleNamespace(weights=weights),
            ),
            "custom.Assemble@1": SimpleNamespace(
                spec={"inputs": inputs, "output": "Report", "params": {}},
                execute=_assemble,
            ),
        }
        self.enterContext(use_pieces(pieces))
        self.pieces = pieces
        self.nodes = {
            "data": {"type": "custom.Batch@1"},
            "forest": {"type": "model.Define@1", "params": {"algorithm": "forest"}},
            "fit": {
                "type": "table.Fit@1",
                "inputs": {"data": "data", "definition": "forest"},
            },
            "network": {"type": "custom.Network@1"},
            "loss": {"type": "custom.Loss@1"},
            "optimizer": {"type": "custom.Optimizer@1"},
            "assemble": {
                "type": "custom.Assemble@1",
                "inputs": {name: name for name in inputs},
            },
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def test_shared_definitions_create_independent_weights_and_optimizers(self):
        self.nodes["again"] = self.nodes["assemble"].copy()
        graph = parse_python(generate_python(self.graph))
        self.assertEqual(graph, self.graph)
        with patch("package.nodes.catalog.fit_table") as fit:
            results = WorkflowSession().run_all(graph)
        fit.assert_called_once_with(data=results["data"], definition=results["forest"])
        for key in ("data", "network", "loss", "optimizer"):
            self.pieces[self.nodes[key]["type"]].execute.assert_called_once_with()
        first, second = results["assemble"], results["again"]
        self.assertIsNot(first.weights, second.weights)
        self.assertIsNot(first.optimizer, second.optimizer)
        for result in (first, second):
            self.assertIs(result.optimizer.weights, result.weights)
            self.assertEqual(result.loss, 2)

    def test_component_requirements_are_local_to_each_training_entry(self):
        self.pieces["custom.Other@1"] = _source(_component("optimizer", "other"), None)
        self.nodes["other"] = {"type": "custom.Other@1"}
        for target, port, ref, code in (
            ("fit", "optimizer", "optimizer", "UNKNOWN_INPUT"),
            ("assemble", "optimizer", None, "MISSING_INPUT"),
            ("assemble", "optimizer", "other", "INCOMPATIBLE_PORT"),
            ("assemble", "loss", "optimizer", "INCOMPATIBLE_PORT"),
            ("assemble", "network", "forest", "INCOMPATIBLE_PORT"),
        ):
            inputs = self.nodes[target]["inputs"]
            with self.subTest(target=target, port=port, ref=ref), patch.dict(inputs):
                if ref is None:
                    del inputs[port]
                else:
                    inputs[port] = ref
                with self.assertRaises(NodeError) as caught:
                    run(self.graph, target=target)
                error = caught.exception
                self.assertEqual(
                    (error.node_id, error.port, error.code), (target, port, code)
                )
                self.pieces["custom.Batch@1"].execute.assert_not_called()
