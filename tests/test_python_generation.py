"""只运行测试自己构造的脚本，核对脚本和工作流的计算结果。"""

import ast
from importlib.util import find_spec
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.runtime.engine import run
from package.runtime.python_view import generate_python
from package.shared._error import GmlError


class GenerationTests(unittest.TestCase):
    def test_local_script_matches_engine(self):
        nodes = {
            "sample": {
                "type": "table.FirstRows@1",
                "inputs": {"data": "原表"},
                "params": {"count": 1},
            },
            "原表": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        source = generate_python(graph)
        self.assertIn("sample = ml.first_rows(data=原表, count=1)", source)
        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, {"GML_DATA_DIR": root}),
        ):
            Path(root, "样本.csv").write_text("分数\n11\n22\n", encoding="utf-8")
            scope = {}
            exec(source, scope)
            expected = run(graph, target="sample", directory=root)
            self.assertTrue(scope["sample"].equals(expected))

    def test_table_order_and_identifiers(self):
        nodes = {
            k: {"type": "dataset.File@1"} for k in ("class", "ml", "2-表", "a", "b")
        }
        nodes["t"] = {"type": "table.Merge@1", "inputs": {"tables": ["b", "a", "b"]}}
        code = generate_python({"schemaVersion": 1, "nodes": nodes})
        self.assertIn("ml.merge_columns(tables=[b, a, b])", code)
        names = [
            s.targets[0].id for s in ast.parse(code).body if isinstance(s, ast.Assign)
        ]
        self.assertEqual(len(set(names)), len(nodes))
        self.assertNotIn("ml", names)

    def test_parameter_text_remains_literal(self):
        text = "x')\nother = ml.read_table(file='b.csv') #"
        node = {"type": "dataset.File@1", "params": {"file": text}}
        module = ast.parse(
            generate_python({"schemaVersion": 1, "nodes": {"data": node}})
        )
        self.assertEqual(len(module.body), 2)
        self.assertEqual(module.body[1].value.keywords[0].value.value, text)

    def test_unknown_fields_and_outputs_are_not_emitted(self):
        nodes = {"raw": {"type": "dataset.File@1"}}
        for extra in (
            {"inputs": {"data": "raw.bad"}},
            {"params": {"directory": "."}},
            {"params": {"count": float("inf")}},
            {"inputs": {"data": []}},
        ):
            nodes["step"] = {"type": "table.FirstRows@1", **extra}
            with self.subTest(extra=extra), self.assertRaises(GmlError):
                generate_python({"schemaVersion": 1, "nodes": nodes})

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_prediction_and_evaluation_match_engine(self):
        nodes = {
            "source": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "source"},
                "params": {"target": "target"},
            },
            "prep": {
                "type": "table.Prepare@1",
                "inputs": {"data": "cut.first", "other": "cut.second"},
            },
            "fit": {"type": "table.Fit@1", "inputs": {"data": "prep.prepared"}},
            "predict": {"type": "table.Predict@1", "inputs": {"data": "fit.fitted"}},
            "report": {"type": "table.Evaluate@1", "inputs": {"data": "predict"}},
        }
        graph = {"schemaVersion": 1, "nodes": nodes}
        code = generate_python(graph)
        self.assertIn("ml.predict_table(data=fit.predictions)", code)
        scope = {}
        exec(code, scope)
        self.assertEqual(scope["report"].metrics, run(graph, target="report").metrics)
        self.assertEqual(scope["predict"].height, 30)
