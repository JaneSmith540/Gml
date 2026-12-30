"""登记测试模型，检查完整输入组合和可选任务。"""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from package.nodes.evaluate.definition import SPEC as EVALUATE
from package.nodes.split.definition import SPEC as SPLIT
from package.nodes.train.definition import SPEC as TRAIN

from .metrics import METRICS, TASK_METRICS
from .registry import models_for, search_catalog, resolve_training_input
from .specs import ModelSpec
from .tasks import TRAINING_TASKS, task_field


class TaskCatalogTests(unittest.TestCase):
    def test_only_training_offers_specific_tasks(self):
        fields = TRAIN["params"]
        self.assertEqual(list(fields)[:3], ["task", "modalities", "target"])
        field = fields["task"]
        self.assertEqual(field["default"], "auto")
        self.assertEqual(
            field["options"],
            [
                "auto",
                "classification",
                "binary",
                "multiclass",
                "multilabel",
                "regression",
                "quantile",
                "multioutput",
                "forecasting",
            ],
        )
        self.assertEqual(list(field["optionLabels"]), field["options"])
        for piece in (SPLIT, EVALUATE):
            common = piece["params"]["task"]
            self.assertNotIn("families", common)
            self.assertEqual(
                common["options"], ["auto", "classification", "regression"]
            )

    def test_task_catalog_describes_results_and_independent_pieces(self):
        field = task_field(training=True)
        self.assertNotIn("scenes", field)
        families = field["families"]
        self.assertEqual(
            [family["label"] for family in families],
            [
                "分类",
                "回归",
                "时间序列预测",
                "目标检测",
                "分割",
                "实体识别",
                "匹配",
                "检索",
                "排序",
                "特征提取",
                "聚类",
                "降维",
                "异常检测",
                "密度估计",
            ],
        )
        catalog = search_catalog()
        for family in families:
            key = family["id"]
            self.assertTrue(family["description"])
            self.assertEqual(family["label"], catalog["tasks"][key])
            if "piece" in family:
                self.assertEqual(family["piece"], catalog["taskPieces"][key])
                self.assertNotIn(key, field["options"])
        self.assertEqual(catalog["taskPieces"]["matching"], "文本相似度")
        self.assertEqual(catalog["taskPieces"]["extraction"], "提取特征")
        for mode in ("few_shot", "zero_shot"):
            self.assertIn(mode, catalog["learningModes"])
            self.assertNotIn(mode, catalog["modalities"])

    def test_only_full_supported_input_combinations_are_accepted(self):
        for key, modalities in (
            ("regression", []),
            ("classification", "text"),
            ("binary", [["image"]]),
            ("binary", ["text", "text"]),
            ("multilabel", ["text"]),
            ("image_classification", ["text"]),
            ("regression", ["audio"]),
            ("forecasting", ["tabular"]),
        ):
            with (
                self.subTest(task=key, inputs=modalities),
                self.assertRaisesRegex(ValueError, "模态"),
            ):
                resolve_training_input(key, modalities)

    def test_input_defaults_also_resolve_legacy_tasks(self):
        catalog = search_catalog()
        self.assertEqual(len(catalog["taskDefaults"]), 7)
        for key, setup in catalog["taskDefaults"].items():
            with self.subTest(legacy=key):
                canonical = catalog["execution"][key]
                self.assertEqual(
                    resolve_training_input(key, None),
                    (canonical, tuple(setup["modalities"]), setup["algorithm"]),
                )
        for setup in catalog["inputs"]:
            for key, default in setup["defaults"].items():
                inputs = tuple(setup["modalities"])
                self.assertEqual(
                    resolve_training_input(key, list(reversed(inputs))),
                    (key, inputs, default),
                )

    def test_execution_and_metrics_depend_on_task(self):
        variants = [
            item
            for family in task_field(training=True)["families"]
            for item in family["tasks"]
        ]
        self.assertEqual([item["id"] for item in variants], list(TRAINING_TASKS))
        for item in variants:
            with self.subTest(task=item["id"]):
                for field in ("example", "inputs", "parameters", "outputs"):
                    self.assertTrue(item[field].strip())
                execution = TRAINING_TASKS[item["id"]]
                self.assertEqual(item["execution"], execution)
                self.assertEqual(
                    item["metrics"], [METRICS[m].label for m in TASK_METRICS[execution]]
                )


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
