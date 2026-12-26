"""登记测试模型，检查完整输入组合和可选任务。"""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from .registry import models_for, search_catalog
from .specs import ModelSpec
from .tasks import task_field


class RegistryTests(unittest.TestCase):
    def setUp(self):
        model = ModelSpec(
            cls=object,
            execution=Mock(),
            task="classification",
            parameters=frozenset(),
            label="测试模型",
            aliases=(),
            group="测试",
            provider="example",
            learning_mode="supervised",
            modalities=("text", "image"),
            tasks=("binary", "multiclass"),
        )
        self.models = {
            "Pair": model,
            "Table": replace(model, modalities=("tabular",), tasks=("binary",)),
        }
        self.providers = {"example": ("测试库", lambda: self.models)}
        self.enterContext(patch("package.shared.ml.registry.PROVIDERS", self.providers))

    def test_requires_all_modalities_and_filters_by_task(self):
        self.assertEqual(models_for(("image",)), {})
        self.assertEqual(models_for(("text",)), {})
        for task in ("binary", "multiclass", "classification"):
            self.assertEqual(list(models_for(("image", "text"), task=task)), ["Pair"])
        self.assertEqual(list(models_for(("tabular",), task="binary")), ["Table"])
        self.assertEqual(models_for(("tabular",), task="multiclass"), {})
        self.assertEqual(models_for(("tabular",), task="regression"), {})

    def test_workflow_choices_exclude_search_only_tasks(self):
        catalog = search_catalog()
        self.assertEqual(catalog["providers"], {"example": "测试库"})
        self.assertEqual(catalog["execution"]["binary"], "classification")
        self.assertIsNone(catalog["execution"]["clustering"])
        self.assertEqual(
            task_field()["options"], ["auto", "classification", "regression"]
        )

    def test_duplicate_names_are_not_silently_replaced(self):
        self.providers["other"] = ("另一个模型库", lambda: self.models)
        with self.assertRaisesRegex(ValueError, "重复注册"):
            models_for(("tabular",))
