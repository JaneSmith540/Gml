"""模型能力既适用于普通 Python 对象，也适用于有条件提供方法的估计器。"""

from dataclasses import FrozenInstanceError
from functools import cached_property
from importlib.util import find_spec
import json
import unittest

from package.shared._error import GmlError

from .model import Model


class ModelTests(unittest.TestCase):
    def test_json_is_stable_and_independent_of_the_declaration(self):
        model = Model("transform", "predict", "predict")
        expected = {"kind": "Model", "capabilities": ["predict", "transform"]}
        self.assertEqual(json.loads(json.dumps(model.to_dict())), expected)
        model.to_dict()["capabilities"].clear()
        self.assertEqual(model, Model("predict", "transform"))
        with self.assertRaises(FrozenInstanceError):
            model.capabilities = frozenset()

    def test_one_object_can_supply_several_capabilities(self):
        class Cluster:
            def predict(self, data):
                raise AssertionError("不应执行预测")

            def transform(self, data):
                raise AssertionError("不应执行转换")

            predict_proba = None

        model = Model.from_object(Cluster())
        self.assertTrue(Model("predict", "transform").accepts(model))
        self.assertTrue(Model("predict").accepts(model))
        self.assertFalse(Model("predict_proba").accepts(model))
        self.assertFalse(Model().accepts({"kind": "Data"}))

    def test_custom_methods_without_reading_properties(self):
        class Custom:
            @staticmethod
            def embed(data):
                return data

            @classmethod
            def score_rows(cls, data):
                return data

            @cached_property
            def predictions(self):
                raise AssertionError("不应计算预测表")

            @property
            def predict(self):
                raise AssertionError("不应触发属性")

        obj = Custom()
        self.assertEqual(Model.from_object(obj), Model())
        self.assertEqual(Model.from_object(obj, extra="embed"), Model("embed"))
        self.assertEqual(
            Model.from_object(obj, extra=("embed", "score_rows", "predictions")),
            Model("embed", "score_rows"),
        )

    def test_invalid_capability_names(self):
        for name in ("", "fit()", "predict proba", "__dict__", 3):
            with self.subTest(name=name), self.assertRaises(GmlError) as caught:
                Model(name)
            self.assertEqual(caught.exception.field, "capabilities")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_sklearn_exposes_only_available_methods(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        self.assertEqual(
            Model.from_object(scaler), Model("fit", "transform", "inverse_transform")
        )
        pipeline = make_pipeline(scaler, LogisticRegression())
        self.assertEqual(
            Model.from_object(pipeline), Model("fit", "predict", "predict_proba")
        )
