"""同一份模型定义可同时用于不同配置。"""

from importlib.util import find_spec
from inspect import signature
import unittest

from package.shared._error import GmlError
from package.shared.protocol.ports import Ports

from ..define.definition import SPEC as DEFINE
from ..define.execute import define_model
from ..infer.definition import SPEC as INFER
from ..train.definition import SPEC as FIT
from .definition import SPEC
from .execute import configure_model
from .preview import preview


class ConfigurationTests(unittest.TestCase):
    def test_defaults_and_independent_settings(self):
        defaults = {
            name: param.default
            for name, param in signature(configure_model).parameters.items()
            if name != "definition"
        }
        self.assertEqual(defaults, {k: p["default"] for k, p in SPEC["params"].items()})
        selection = define_model(algorithm="tree")
        first = configure_model(selection)
        second = configure_model(selection, max_depth=3, seed=8)
        self.assertEqual((first.max_depth, first.seed, first.kwargs), (6, 42, {}))
        self.assertEqual((second.max_depth, second.seed), (3, 8))
        self.assertEqual(first.algorithm, second.algorithm)
        self.assertFalse(hasattr(first, "predict"))
        info = preview(second)
        self.assertIn("已配置", info["summary"])
        stats = {item["label"]: item["value"] for item in info["stats"]}
        self.assertEqual(stats["树的最大深度"], 3)
        self.assertEqual(stats["随机种子"], 8)

    def test_configure_requires_a_plain_definition(self):
        ports = Ports.from_spec(SPEC)
        source = Ports.from_spec(DEFINE).outputs["output"]
        output = ports.outputs["output"]
        self.assertTrue(ports.accepts("definition", source))
        self.assertFalse(ports.accepts("definition", output))
        self.assertTrue(Ports.from_spec(FIT).accepts("definition", output))
        self.assertFalse(Ports.from_spec(INFER).accepts("model", output))
        for value in (None, {}, configure_model(define_model())):
            with self.subTest(value=value), self.assertRaises(GmlError) as caught:
                configure_model(value)
            self.assertEqual(caught.exception.port, "definition")

    def test_invalid_configuration_names_the_field(self):
        definition = define_model()
        for field, value in (("seed", -1), ("max_depth", 0), ("kwargs", [])):
            with self.subTest(field=field), self.assertRaises(GmlError) as caught:
                configure_model(definition, **{field: value})
            self.assertEqual(caught.exception.field, field)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_preview_uses_overrides_and_only_shows_relevant_fields(self):
        definition = define_model(algorithm="RandomForestClassifier")
        model = configure_model(definition, max_depth=4, kwargs={"max_depth": None})
        stats = {s["label"]: s["value"] for s in preview(model)["stats"]}
        self.assertEqual(stats["树的最大深度"], "不限")
        self.assertNotIn("max_depth", stats)
        ridge = configure_model(define_model(algorithm="Ridge"))
        self.assertNotIn("树的最大深度", [s["label"] for s in preview(ridge)["stats"]])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_options_cannot_change_through_input_or_output(self):
        kwargs = {"hidden_layer_sizes": [12, 8]}
        model = configure_model(define_model(algorithm="MLPClassifier"), kwargs=kwargs)
        kwargs["hidden_layer_sizes"].append(9)
        model.kwargs["hidden_layer_sizes"].clear()
        self.assertEqual(model.kwargs, {"hidden_layer_sizes": [12, 8]})

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_shortcut_accepts_task_specific_options_but_not_a_mixture(self):
        definition = define_model(algorithm="linear")
        configure_model(definition, kwargs={"C": 0.25})
        configure_model(definition, kwargs={"positive": True})
        with self.assertRaises(GmlError) as caught:
            configure_model(definition, kwargs={"C": 0.25, "positive": True})
        self.assertEqual(caught.exception.field, "kwargs.positive")
