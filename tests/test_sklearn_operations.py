"""用实际安装的 sklearn 核对「算法处理」入口，验证解压后的运行包。"""

from importlib import import_module
from importlib.util import find_spec
from inspect import signature
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import polars as pl

from package.nodes.editor import editor_catalog
from package.nodes.operation.definition import TYPE
from package.nodes.operation.estimators import _classes
from package.nodes.operation.registry import OPERATIONS
from package.runtime import steps as ml
from package.runtime.bundle import build_bundle
from package.shared._error import GmlError


class OperationCatalogTests(unittest.TestCase):
    def test_missing_numpy_is_reported_before_table_conversion(self):
        data = pl.DataFrame({"a": [1, 2, 3]})
        with patch.dict(sys.modules, {"numpy": None}), patch.object(
            pl.DataFrame, "to_numpy", side_effect=AssertionError("不应转换表格")
        ):
            with self.assertRaises(GmlError) as caught:
                ml.sklearn_operation(data)
        self.assertEqual(caught.exception.code, "MISSING_SKLEARN")
        self.assertIn("pip install", caught.exception.message)

    def test_unavailable_without_sklearn(self):
        with patch("package.nodes.catalog.find_spec", return_value=None):
            self.assertNotIn(TYPE, editor_catalog())
        # patch.dict 退出时会移除期间首次导入的模块，NumPy 的扩展不能重复加载。
        if find_spec("numpy"):
            import_module("numpy")
        _classes.cache_clear()
        with patch.dict(sys.modules, {"sklearn.utils.discovery": None}):
            with self.assertRaises(GmlError) as caught:
                ml.sklearn_operation(pl.DataFrame({"a": [1, 2, 3]}))
        self.assertEqual(caught.exception.code, "MISSING_SKLEARN")


@unittest.skipUnless(find_spec("sklearn"), "需要安装 sklearn")
class CoverageTests(unittest.TestCase):
    def test_catalog_matches_public_classes(self):
        from sklearn.utils.discovery import all_estimators

        expected = (
            dict(all_estimators()).keys()
            - dict(all_estimators(type_filter=["classifier", "regressor"])).keys()
        )
        field = editor_catalog()[TYPE]["params"]["method"]
        self.assertEqual(set(OPERATIONS), expected)
        self.assertCountEqual(field["options"], expected)
        self.assertEqual(set(field["optionLabels"]), expected)
        self.assertEqual(set(field["operations"]), expected)
        for name, op in field["operations"].items():
            with self.subTest(name=name):
                self.assertIn(name, field["optionLabels"][name])
                self.assertIn(op["task"], field["tasks"])
                self.assertTrue(op["inputs"] and op["outputs"])
                self.assertIsInstance(op["defaults"], dict)
                self.assertIsInstance(op["target"], bool)

    def test_files_and_cache_are_never_configured_from_parameters(self):
        from sklearn.utils.discovery import all_estimators

        data = pl.DataFrame({"输入": ["示例文本", "测试文本"]})
        for name, cls in all_estimators():
            if name not in OPERATIONS:
                continue
            fields = signature(cls).parameters
            for key in {"input", "memory"} & fields.keys():
                with (
                    self.subTest(name=name, key=key),
                    self.assertRaises(GmlError) as caught,
                ):
                    ml.sklearn_operation(
                        data if key == "input" else pl.DataFrame({"a": [1, 2, 3]}),
                        method=name,
                        kwargs={key: "filename" if key == "input" else "cache"},
                    )
                self.assertEqual(caught.exception.field, f"kwargs.{key}")

    def test_unpacked_workflow_runs_in_separate_process(self):
        nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
            "group": {
                "type": TYPE,
                "inputs": {"data": "raw"},
                "params": {"method": "KMeans", "kwargs": {"n_clusters": 2}},
            },
            "save": {
                "type": "table.Export@1",
                "inputs": {"data": "group"},
                "params": {"filename": "结果.csv"},
            },
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bundle = build_bundle({"schemaVersion": 1, "nodes": nodes}, root)
            with ZipFile(root / bundle["file"]) as archive:
                archive.extractall(root)
            (root / "data").mkdir()
            pl.DataFrame({"x": [0, 1, 100, 101]}).write_csv(root / "data" / "样本.csv")
            process = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "run.py"],
                cwd=root,
                capture_output=True,
                encoding="utf-8",
                timeout=90,
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k not in {"PYTHONPATH", "GML_PIECES_DIR"}
                },
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            labels = pl.read_csv(root / "output" / "结果.csv")["簇编号"]
            self.assertEqual(labels.n_unique(), 2)
            self.assertEqual(labels[0], labels[1])
            self.assertEqual(labels[2], labels[3])
