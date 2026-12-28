"""验证受信目录、版本、命名输出和原生 Python 对象传递。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.nodes.custom import load_pieces, use_pieces
from package.nodes.editor import editor_catalog
from package.runtime.engine import run
from package.runtime.kernel import _Workspace
from package.runtime.python_view import generate_python, parse_python
from package.runtime import steps as ml
from package.shared._error.base import GmlError


def port(name):
    return {"label": name, "type": name}


class CustomTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, key, code, **fields):
        spec = {
            "id": key,
            "label": key,
            "version": 1,
            "outputs": {"output": port("Any")},
            **fields,
        }
        (self.root / f"{key}_{spec['version']}.py").write_text(
            f"PIECE = {spec!r}\n{code}\n", encoding="utf-8"
        )

    def test_invalid_port_fields_fail_when_loading_the_piece(self):
        for value in (
            {"kind": "Model", "capabilities": "predict"},
            {"kind": "Model", "state": "trained"},
            {"kind": "Model", "role": []},
            {"kind": "Model", "provider": "bad name"},
            {"kind": "Model", "modalities": ["tabular"]},
            {"kind": "Data", "format": "Table", "role": "loss"},
            {"kind": "Data", "format": "Tensor", "modalities": "text"},
            {"kind": "Data", "format": "Tensor", "modalities": ["unknown"]},
            {"kind": "Optimizer"},
        ):
            self.write(
                "Rows",
                "def execute(): pass",
                outputs={"output": {"label": "结果", "type": value}},
            )
            with self.subTest(value=value), self.assertRaises(GmlError) as caught:
                load_pieces(self.root)
            self.assertEqual(caught.exception.code, "CUSTOM_DEFINITION")
            self.assertIn("Rows_1.py", caught.exception.message)

    def test_only_referenced_version_executes(self):
        self.write("Rows", "raise RuntimeError()\ndef execute(): return 5")
        self.write(
            "Rows",
            "def execute(count): return count",
            version=2,
            params={"count": {"kind": "int", "label": "行数", "default": 6}},
        )
        pieces = load_pieces(self.root)
        (self.root / "Rows_2.py").unlink()
        with use_pieces(pieces):
            self.assertIn("custom.Rows@1", editor_catalog())
            self.assertEqual(ml.custom("custom.Rows@2"), 6)
            self.assertEqual(ml.custom("custom.Rows@2", count=3), 3)
            with use_pieces({}), self.assertRaisesRegex(GmlError, "尚未注册"):
                ml.custom("custom.Rows@2")
            self.assertEqual(ml.custom("custom.Rows@2"), 6)

    def test_objects_and_named_outputs(self):
        self.write(
            "Source",
            "def execute(): return {'left':{1,2,3}, 'right':2}",
            outputs={"left": port("Set"), "right": port("Scalar")},
        )
        self.write(
            "Size",
            "def execute(data,n): return len(data)*n",
            inputs={"data": port("Set"), "n": port("Any")},
        )
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "src": {"type": "custom.Source@1"},
                "out": {
                    "type": "custom.Size@1",
                    "inputs": {"data": "src.left", "n": "src.right"},
                },
            },
        }
        with use_pieces(load_pieces(self.root)):
            script = generate_python(graph)
            self.assertEqual(parse_python(script), graph)
            namespace = {}
            exec(script, namespace)
            self.assertEqual(namespace["out"], 6)
            self.assertEqual(run(graph, target="src.left"), {1, 2, 3})
            workspace = _Workspace(None, None)
            info = workspace.handle("run-all", {"graph": graph})
            self.assertEqual(info["preview"]["summary"], "6")
            info = workspace.handle(
                "page", {"runId": info["runId"], "target": "src", "offset": 0}
            )
            self.assertEqual(info["preview"]["summary"], "2 个输出")
            self.assertIn("src.left", info["targets"])
            part = workspace.handle(
                "page", {"runId": info["runId"], "target": "src.right", "offset": 0}
            )
            self.assertEqual(part["preview"]["summary"], "2")

    def test_reject_invalid_parameters_before_export(self):
        self.write(
            "Rate",
            "def execute(rate): return rate",
            params={
                "rate": {"kind": "float", "label": "比例", "default": 0.5, "min": 0}
            },
        )
        graph = {
            "schemaVersion": 1,
            "nodes": {"x": {"type": "custom.Rate@1", "params": {"rate": -1.0}}},
        }
        with use_pieces(load_pieces(self.root)):
            with self.assertRaisesRegex(GmlError, "比例"):
                generate_python(graph)
            with self.assertRaisesRegex(GmlError, "每个拼图输入"):
                ml.custom("custom.Rate@1", 1)

    def test_mismatch_warns_but_unknown_output_fails(self):
        self.write(
            "Sample", "def execute(): return 'a'", outputs={"output": port("Word")}
        )
        self.write(
            "Read", "def execute(data): return data", inputs={"data": port("Token")}
        )
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "a": {"type": "custom.Sample@1"},
                "b": {"type": "custom.Read@1", "inputs": {"data": "a"}},
            },
        }
        with use_pieces(load_pieces(self.root)):
            with self.assertWarnsRegex(UserWarning, "继续运行"):
                self.assertEqual(run(graph, target="b"), "a")
            graph["nodes"]["b"]["inputs"]["data"] = "a.unknown"
            with self.assertRaisesRegex(GmlError, "出口|默认输出"):
                run(graph, target="b")

    def test_invalid_definition_and_duplicate(self):
        self.write("Broken", "def execute(): pass", requirements=["-r other.txt"])
        with self.assertRaisesRegex(GmlError, "Broken_1.py"):
            load_pieces(self.root)
        self.write("Broken", "def execute(): pass")
        (self.root / "copy.py").write_bytes((self.root / "Broken_1.py").read_bytes())
        with self.assertRaisesRegex(GmlError, "重复"):
            load_pieces(self.root)

    def test_invalid_code_and_result(self):
        self.write("Test", "def execute(): return 1", outputs={"score": port("Scalar")})
        with use_pieces(load_pieces(self.root)):
            with self.assertRaisesRegex(GmlError, "score"):
                ml.custom("custom.Test@1")
            with self.assertRaises(GmlError):
                parse_python(
                    "from package.runtime import steps as ml\nx = ml.custom(open('foo'))"
                )
            with self.assertRaises(GmlError):
                ml.custom("dataset.File@1")

    def test_custom_dataclass(self):
        self.write(
            "Object",
            "from dataclasses import dataclass\n@dataclass\nclass Box:\n    n: int\ndef execute(): return Box(17)",
        )
        path = self.root / "Object_1.py"
        path.write_text(
            "from __future__ import annotations\n" + path.read_text("utf-8"),
            encoding="utf-8",
        )
        with use_pieces(load_pieces(self.root)):
            self.assertEqual(ml.custom("custom.Object@1").n, 17)

    def test_opaque_value_does_not_call_repr(self):
        self.write(
            "Object",
            "class Box:\n    def __repr__(self): raise RuntimeError()\ndef execute(): return Box()",
        )
        with use_pieces(load_pieces(self.root)):
            info = _Workspace(None, None).handle(
                "run",
                {
                    "graph": {
                        "schemaVersion": 1,
                        "nodes": {"a": {"type": "custom.Object@1"}},
                    },
                    "target": "a",
                },
            )
            self.assertEqual(info["preview"]["summary"], "Box")
