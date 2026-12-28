"""同一组端口在运行、生成 Python 和应用 Python 时应得到相同的检查结果。"""

from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from package.nodes.custom import use_pieces
from package.runtime.engine import run
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError
from package.shared.protocol.data import Data
from package.shared.protocol.model import Model


class PortExecutionTests(unittest.TestCase):
    def setUp(self):
        # 通过临时拼图目录注入严格声明，无需安装测试所用的模型库。
        self.outputs = {
            "data": Data("Tensor", modalities=("image", "text")),
            "loss": Model(role="loss", state="definition", provider="pytorch"),
            "model": Model("predict", "transform", role="estimator", state="ready"),
        }
        inputs = {
            "data": Data("Tensor", modalities=("text", "image")),
            "loss": Model(role="loss", state="definition", provider="pytorch"),
            "model": "Fitted",
        }
        values = SimpleNamespace(
            data=[-3, 1], model=SimpleNamespace(predict=sum), loss=abs
        )
        self.source = Mock(return_value=values)
        pieces = {
            "custom.Source@1": SimpleNamespace(
                spec={"inputs": {}, "outputs": self.outputs, "params": {}},
                execute=self.source,
            ),
            "custom.Score@1": SimpleNamespace(
                spec={"inputs": inputs, "output": Data("Scalar"), "params": {}},
                execute=lambda data, model, loss: loss(model.predict(data)),
            ),
        }
        self.enterContext(use_pieces(pieces))
        self.graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {"type": "custom.Source@1"},
                "score": {
                    "type": "custom.Score@1",
                    "inputs": {name: f"source.{name}" for name in inputs},
                },
            },
        }

    def test_round_trip_accepts_extra_capabilities_and_reordered_modalities(self):
        restored = parse_python(generate_python(self.graph))
        self.assertEqual(restored, self.graph)
        self.source.assert_not_called()
        self.assertEqual(run(restored, target="score"), 2)
        self.source.assert_called_once_with()

    def test_invalid_ports_are_rejected_before_execution(self):
        checks = (
            partial(generate_python, self.graph),
            partial(parse_python, generate_python(self.graph)),
            partial(run, self.graph, target="score"),
        )
        for port, provided in (
            ("loss", Model(role="optimizer", state="definition", provider="pytorch")),
            ("loss", Model(role="loss", state="definition", provider="other")),
            ("model", Model("predict", role="estimator", state="definition")),
            ("data", Data("Tensor", modalities=("image",))),
            ("data", Data("Tensor", modalities=("image", "text", "audio"))),
        ):
            for check in checks:
                with (
                    self.subTest(
                        check=check.func.__name__, port=port, provided=provided
                    ),
                    patch.dict(self.outputs, {port: provided}),
                ):
                    with self.assertRaises(GmlError) as caught:
                        check()
                    error = caught.exception
                    self.assertEqual(error.code, "INCOMPATIBLE_PORT")
                    self.assertEqual((error.node_id, error.port), ("score", port))
                    self.assertEqual(error.details["provided"], provided.to_dict())
                    self.source.assert_not_called()
