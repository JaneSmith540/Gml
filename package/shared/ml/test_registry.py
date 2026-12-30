"""登记测试模型，检查完整输入组合和可选任务。"""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

from package.nodes.evaluate.definition import SPEC as EVALUATE
from package.nodes.split.definition import SPEC as SPLIT
from package.nodes.train.definition import SPEC as TRAIN

from .metrics import METRICS, TASK_METRICS
from .registry import models_for, search_catalog
from .specs import ModelSpec
from .tasks import TRAINING_TASKS, task_field


class TaskCatalogTests(unittest.TestCase):
    def test_only_training_offers_specific_tasks(self):
        field = TRAIN["params"]["task"]
        self.assertEqual(field["default"], "auto")
        self.assertEqual(
            field["options"],
            [
                "auto",
                "classification",
                "binary",
                "multiclass",
                "regression",
                "quantile",
                "multilabel",
                "multioutput",
                "forecasting",
                "text_classification",
                "text_regression",
                "image_classification",
                "image_regression",
                "image_text_classification",
                "image_text_regression",
            ],
        )
        self.assertEqual(list(field["optionLabels"]), field["options"])
        for piece in (SPLIT, EVALUATE):
            common = piece["params"]["task"]
            self.assertNotIn("scenes", common)
            self.assertEqual(
                common["options"], ["auto", "classification", "regression"]
            )

    def test_scenes_describe_every_search_task(self):
        scenes = TRAIN["params"]["task"]["scenes"]
        self.assertEqual(
            [scene["id"] for scene in scenes],
            ["tabular", "time_series", "multimodal", "extension"],
        )
        catalog = search_catalog()
        included = set()
        for scene in scenes:
            self.assertTrue(scene["tasks"])
            for task in scene["tasks"]:
                key = task["id"]
                included.add(key)
                with self.subTest(scene=scene["id"], task=key):
                    self.assertEqual(task["label"], catalog["tasks"][key])
                    for field in ("example", "inputs", "parameters", "outputs"):
                        self.assertTrue(task[field].strip())
        # 旧工作流仍可用通用的「分类」，新面板展示各场景的具体任务。
        self.assertEqual(included | {"classification"}, catalog["tasks"].keys())
        for mode in ("few_shot", "zero_shot"):
            self.assertIn(mode, catalog["learningModes"])
            self.assertNotIn(mode, catalog["modalities"])

    def test_execution_and_metrics_depend_on_scene_and_task(self):
        tasks = {
            (scene["id"], item["id"]): item
            for scene in task_field(training=True)["scenes"]
            for item in scene["tasks"]
        }
        self.assertEqual(tasks["multimodal", "extraction"]["piece"], "提取特征")
        self.assertEqual(search_catalog()["taskPieces"]["extraction"], "提取特征")
        self.assertNotIn("extraction", task_field(training=True)["options"])
        self.assertEqual(tasks["multimodal", "text_similarity"]["piece"], "文本相似度")
        self.assertNotIn("piece", tasks["multimodal", "matching"])
        self.assertNotIn("text_similarity", task_field(training=True)["options"])
        self.assertNotIn(("multimodal", "regression"), tasks)
        self.assertNotIn(("tabular", "classification"), tasks)
        self.assertEqual(
            {pair for pair, item in tasks.items() if item["available"]},
            {
                ("tabular", key)
                for key in (
                    "binary",
                    "multiclass",
                    "regression",
                    "quantile",
                    "multilabel",
                    "multioutput",
                )
            }
            | {
                ("time_series", "forecasting"),
                ("multimodal", "text_classification"),
                ("multimodal", "text_regression"),
                ("multimodal", "image_classification"),
                ("multimodal", "image_regression"),
                ("multimodal", "image_text_classification"),
                ("multimodal", "image_text_regression"),
            },
        )
        for (scene, key), item in tasks.items():
            with self.subTest(scene=scene, task=key):
                if not item["available"]:
                    self.assertIsNone(item["execution"])
                    self.assertEqual(item["metrics"], [])
                    continue
                execution = TRAINING_TASKS[key]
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
