"""验证训练和逐折重训沿用同一份模型注册声明。"""

from dataclasses import dataclass, replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import polars as pl

from package.nodes.train.definition import with_estimators
from package.shared._error import GmlError
from package.shared.training import train

from . import registry
from .specs import ModelSpec


@dataclass(frozen=True)
class _Mean:
    offset: int
    value: float = 0

    def predict(self, x):
        return [self.value + self.offset] * len(x)


class _MeanExecution:
    """模型只提供预测方法，训练逻辑由模型库提供。"""

    def fields(self, spec):
        return {"offset": {"default": 0, "number": "int"}}

    def create(self, spec, *, algorithm, seed, max_depth, kwargs):
        return spec.cls(kwargs["offset"])

    def fit(self, model, x, y):
        return replace(model, value=y.mean())

    def refit(self, model, x, y):
        return self.fit(model, x, y)


@unittest.skipUnless(find_spec("sklearn"), "表格预处理和分折需要 sklearn")
class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame({"特征": range(12), "目标": range(12)})

    def _register_forests(self):
        forest = registry.models_for(("tabular",))["RandomForestRegressor"]
        models = {
            "RandomForestRegressor": forest,
            "Shallow": replace(forest, label="浅层森林"),
            "Deep": replace(forest, label="深层森林"),
        }
        providers = {"sklearn": ("scikit-learn", lambda: models)}
        self.enterContext(patch.object(registry, "PROVIDERS", providers))
        return models

    def _train(self, name, **params):
        return train(
            self.data, target="目标", task="regression", algorithm=name, **params
        )

    def test_same_forest_class_preserves_each_registration_across_folds(self):
        self._register_forests()
        depths = {"Shallow": 1, "Deep": 4}
        trained = {
            name: self._train(
                name, max_depth=depth, seed=17, kwargs={"n_estimators": 3}, oof_folds=2
            )
            for name, depth in depths.items()
        }
        for name, result in trained.items():
            with self.subTest(name=name):
                fold = result.refit(self.data.head(8), self.data.tail(4))
                self.assertIsNot(fold.model, result.model)
                for run in (result, fold):
                    self.assertEqual(run.model_id, name)
                    self.assertEqual(run.fitted.model_id, name)
                    self.assertEqual(run.provider, "sklearn")
                    self.assertEqual(run.fitted.provider, "sklearn")
                    self.assertEqual(run.model.max_depth, depths[name])
                    self.assertEqual(run.model.random_state, 17)
                    self.assertEqual(len(run.model.estimators_), 3)
                self.assertEqual(result.predictions["折号"].n_unique(), 2)

    def test_refit_rejects_removed_registration_even_when_class_is_available(self):
        models = self._register_forests()
        result = self._train("Deep", kwargs={"n_estimators": 2})
        del models["Deep"]
        with self.assertRaisesRegex(GmlError, "Deep") as caught:
            result.refit(self.data.head(8), self.data.tail(4))
        self.assertEqual(caught.exception.field, "algorithm")

    def test_refit_rejects_same_registration_from_another_provider(self):
        models = self._register_forests()
        result = self._train("Shallow", kwargs={"n_estimators": 2})
        other = replace(models["Shallow"], provider="other")
        providers = {"other": ("另一个库", lambda: {"Shallow": other})}
        with patch.object(registry, "PROVIDERS", providers):
            with self.assertRaisesRegex(GmlError, "Shallow") as caught:
                result.refit(self.data.head(8), self.data.tail(4))
        self.assertEqual(caught.exception.field, "algorithm")

    def test_provider_supplies_controls_and_fits_a_plain_model(self):
        execution = _MeanExecution()
        model = ModelSpec(
            cls=_Mean,
            task="regression",
            parameters=frozenset({"offset"}),
            label="均值加偏移量",
            aliases=(),
            group="基准模型",
            provider="example",
            learning_mode="supervised",
            modalities=("tabular",),
            tasks=("regression",),
            execution=execution,
        )
        providers = {"example": ("示例库", lambda: {"AdjustedMean": model})}
        self.enterContext(patch.object(registry, "PROVIDERS", providers))
        catalog = with_estimators()["params"]["algorithm"]["estimators"]
        self.assertEqual(catalog["AdjustedMean"]["fields"], execution.fields(model))
        result = self._train("AdjustedMean", kwargs={"offset": 2}, oof_folds=3)
        self.assertEqual(result.fitted.provider, "example")
        self.assertEqual(result.fitted.model_id, "AdjustedMean")
        with patch.object(execution, "refit", wraps=execution.refit) as refit:
            rows = result.predictions
        self.assertEqual(refit.call_count, 3)
        for number in (1, 2, 3):
            train_mean = rows.filter(pl.col("折号") != number)["实际值"].mean()
            values = rows.filter(pl.col("折号") == number)["预测值"].to_list()
            self.assertEqual(values, [train_mean + 2] * 4)
        self.assertEqual(result.fitted.predict(self.data.head(1)), [7.5])
