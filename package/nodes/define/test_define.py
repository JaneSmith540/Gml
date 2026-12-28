"""选择算法只产生定义，不创建训练结果。"""

from importlib.util import find_spec
from inspect import signature
import unittest

from package.shared._error import GmlError
from package.shared.protocol.ports import Ports

from ..editor import editor_catalog
from ..train.definition import SPEC as FIT
from .definition import SPEC, TYPE
from .execute import define_model
from .preview import preview


class DefinitionTests(unittest.TestCase):
    def test_selection_reuses_training_algorithms(self):
        self.assertEqual(SPEC["inputs"], {})
        self.assertEqual(list(SPEC["params"]), ["algorithm"])
        catalog = editor_catalog()
        field = catalog[TYPE]["params"]["algorithm"]
        self.assertEqual(field, catalog["table.Fit@1"]["params"]["algorithm"])
        self.assertEqual(
            field["default"], signature(define_model).parameters["algorithm"].default
        )
        self.assertEqual(define_model().algorithm, field["default"])

    def test_shortcuts_do_not_resolve_a_task_or_train(self):
        for algorithm in ("linear", "tree", "forest"):
            with self.subTest(algorithm=algorithm):
                value = define_model(algorithm=algorithm)
                self.assertEqual(value.algorithm, algorithm)
                self.assertFalse(hasattr(value, "predict"))
                self.assertIn("未训练", preview(value)["summary"])

    def test_definition_is_an_optional_input_to_training(self):
        output = Ports.from_spec(SPEC).outputs["output"]
        self.assertEqual(
            output.to_dict(),
            {
                "kind": "Model",
                "role": "estimator",
                "state": "definition",
                "capabilities": ["configure"],
            },
        )
        self.assertIn("definition", FIT["optionalInputs"])
        self.assertTrue(Ports.from_spec(FIT).accepts("definition", output))
        self.assertFalse(Ports.from_spec(FIT).accepts("data", output))

    def test_invalid_selection_names_the_field(self):
        for algorithm in ("", None, []):
            with (
                self.subTest(algorithm=algorithm),
                self.assertRaises(GmlError) as caught,
            ):
                define_model(algorithm=algorithm)
            self.assertEqual(caught.exception.field, "algorithm")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_named_model_and_unknown_algorithm(self):
        selection = define_model(algorithm="Ridge")
        self.assertIn("岭回归", preview(selection)["summary"])
        with self.assertRaises(GmlError) as caught:
            define_model(algorithm="missing")
        self.assertEqual(caught.exception.field, "algorithm")
