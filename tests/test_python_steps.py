"""检查 Python 入口与拼图声明使用同一组参数。"""

from importlib.util import find_spec
from inspect import signature
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from package.nodes.catalog import specifications
from package.runtime import steps as ml
from package.shared._error import GmlError


class StepsTests(unittest.TestCase):
    def test_public_signatures_match_catalog(self):
        self.assertEqual(len(ml.NAMES), len(set(ml.NAMES.values())))
        for kind, spec in specifications():
            with self.subTest(kind=kind):
                fn = getattr(ml, ml.NAMES[kind])
                arguments = signature(fn).parameters
                self.assertEqual(
                    set(arguments), set(spec["inputs"]) | set(spec["params"])
                )
                for name in spec["inputs"]:
                    self.assertIn(
                        arguments[name].kind,
                        (
                            arguments[name].POSITIONAL_OR_KEYWORD,
                            arguments[name].KEYWORD_ONLY,
                        ),
                    )

    def test_local_inputs_and_explicit_export(self):
        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"GML_DATA_DIR": folder}),
        ):
            os.environ.pop("GML_OUTPUT_DIR", None)
            Path(folder, "我的表.csv").write_text(
                "编号,分数\n007,8\n008,4\n", encoding="utf-8"
            )
            table = ml.read_table(file="我的表.csv", text_columns="编号")
            result = ml.first_rows(table, count=1)
            self.assertEqual(result.rows(), [("007", 8)])
            with self.assertRaises(GmlError):
                ml.export_table(result)
            os.environ["GML_OUTPUT_DIR"] = folder
            ml.export_table(result, filename="结果.csv")
            self.assertEqual(
                ml.read_table(file="结果.csv", text_columns="编号").rows(),
                result.rows(),
            )

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_training_and_evaluation(self):
        table = ml.sklearn_dataset(dataset="load_iris")
        split = ml.split_table(table, target="target")
        prepared = ml.prepare_table(split.first, split.second)
        fit = ml.fit_table(prepared.prepared)
        self.assertEqual(fit.predictions.height, 30)
        self.assertIn("accuracy", ml.evaluate_table(fit.predictions).metrics)
        self.assertEqual(
            ml.infer_table(split.second.drop("target"), fit.fitted).height, 30
        )
