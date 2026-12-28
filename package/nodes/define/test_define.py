"""算法和参数共同定义模型，训练前不创建估计器。"""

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
    def test_model_parameters_and_defaults_match_training(self):
        self.assertEqual(SPEC["inputs"], {})
        catalog = editor_catalog()
        fields = catalog[TYPE]["params"]
        self.assertEqual(set(fields), {"algorithm", "max_depth", "seed", "kwargs"})
        defaults = signature(define_model).parameters
        for key, field in fields.items():
            self.assertEqual(field, catalog["table.Fit@1"]["params"][key])
            self.assertEqual(field["default"], defaults[key].default)
        model = define_model()
        self.assertEqual(
            model.to_params(),
            {"algorithm": "linear", "max_depth": 6, "seed": 42, "kwargs": {}},
        )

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
                "capabilities": [],
            },
        )
        self.assertIn("definition", FIT["optionalInputs"])
        self.assertTrue(Ports.from_spec(FIT).accepts("definition", output))
        self.assertFalse(Ports.from_spec(FIT).accepts("data", output))

    def test_parameters_belong_to_the_definition(self):
        model = define_model(algorithm="forest", max_depth=3, seed=17)
        stats = {item["label"]: item["value"] for item in preview(model)["stats"]}
        self.assertEqual((stats["树的最大深度"], stats["随机种子"]), (3, 17))
        self.assertEqual(
            (model.algorithm, model.max_depth, model.seed), ("forest", 3, 17)
        )
        self.assertFalse(hasattr(model, "predict"))

    def test_invalid_parameter_names_the_field(self):
        for field, value in (
            ("algorithm", ""),
            ("algorithm", []),
            ("seed", -1),
            ("max_depth", 0),
            ("kwargs", []),
        ):
            with self.subTest(field=field), self.assertRaises(GmlError) as caught:
                define_model(**{field: value})
            self.assertEqual(caught.exception.field, field)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_named_model_and_unknown_algorithm(self):
        selection = define_model(algorithm="Ridge")
        self.assertIn("岭回归", preview(selection)["summary"])
        with self.assertRaises(GmlError) as caught:
            define_model(algorithm="missing")
        self.assertEqual(caught.exception.field, "algorithm")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_preview_uses_overrides_and_only_shows_relevant_fields(self):
        model = define_model(
            algorithm="RandomForestClassifier", max_depth=4, kwargs={"max_depth": None}
        )
        stats = {s["label"]: s["value"] for s in preview(model)["stats"]}
        self.assertEqual(stats["树的最大深度"], "不限")
        self.assertNotIn("max_depth", stats)
        ridge = define_model(algorithm="Ridge")
        self.assertNotIn("树的最大深度", [s["label"] for s in preview(ridge)["stats"]])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_options_cannot_change_through_input_or_output(self):
        kwargs = {"hidden_layer_sizes": [12, 8]}
        model = define_model(algorithm="MLPClassifier", kwargs=kwargs)
        kwargs["hidden_layer_sizes"].append(9)
        model.kwargs["hidden_layer_sizes"].clear()
        self.assertEqual(model.kwargs, {"hidden_layer_sizes": [12, 8]})

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_shortcut_accepts_task_specific_options_but_not_a_mixture(self):
        define_model(algorithm="linear", kwargs={"C": 0.25})
        define_model(algorithm="linear", kwargs={"positive": True})
        with self.assertRaises(GmlError) as caught:
            define_model(algorithm="linear", kwargs={"C": 0.25, "positive": True})
        self.assertEqual(caught.exception.field, "kwargs.positive")
