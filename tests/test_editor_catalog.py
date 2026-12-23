"""画布从已安装的拼图读取端口、标签与可编辑参数。"""

from importlib.util import find_spec
import json
import unittest
from unittest.mock import patch

from package.nodes.editor import editor_catalog
from package.nodes.ports import port_catalog


class EditorCatalogTests(unittest.TestCase):
    def test_labels_cover_the_execution_contract(self):
        catalog = json.loads(json.dumps(editor_catalog(), allow_nan=False))
        contracts = port_catalog()
        self.assertEqual(catalog.keys(), contracts.keys())
        for name, piece in catalog.items():
            with self.subTest(name=name):
                self.assertEqual(piece["contract"], contracts[name])
                for direction in ("input", "output"):
                    labels = piece[f"{direction}Labels"]
                    self.assertEqual(
                        labels.keys(), contracts[name][f"{direction}s"].keys()
                    )
                    self.assertTrue(all(labels.values()))
        self.assertEqual(
            catalog["dataset.File@1"]["outputLabels"], {"output": "数据表"}
        )
        self.assertEqual(
            catalog["table.Fit@1"]["outputLabels"],
            {"fitted": "训练好的模型", "predictions": "预测表"},
        )
        self.assertEqual(catalog["table.Merge@1"]["multipleInputs"], {"tables": 2})
        self.assertEqual(catalog["table.Prepare@1"]["optionalInputs"], ["other"])

    def test_without_sklearn_keeps_local_source_without_reading_files(self):
        with (
            patch("package.nodes.catalog.find_spec", return_value=None),
            patch("package.nodes.catalog.read_table") as read,
        ):
            catalog = editor_catalog()
        read.assert_not_called()
        self.assertNotIn("dataset.Sklearn@1", catalog)
        self.assertNotIn("estimators", catalog["table.Fit@1"]["params"]["algorithm"])
        self.assertEqual(catalog["dataset.File@1"]["params"]["file"]["kind"], "file")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_algorithms_keep_shortcuts_and_filter_by_table_support(self):
        field = editor_catalog()["table.Fit@1"]["params"]["algorithm"]
        models = field["estimators"]
        self.assertEqual(field["options"], ["linear", "tree", "forest", *models])
        forest = models["RandomForestClassifier"]
        self.assertEqual(forest["task"], "classification")
        self.assertIn("rf", forest["aliases"])
        self.assertTrue(forest["maxDepth"])
        self.assertEqual(models["Ridge"]["task"], "regression")
        self.assertEqual(field["optionLabels"]["Ridge"], "岭回归")
        self.assertFalse(models["Ridge"]["maxDepth"])
        for name in ("MultiTaskLasso", "CategoricalNB", "VotingClassifier"):
            self.assertNotIn(name, models)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_dataset_options_follow_installed_functions_without_running_them(self):
        from package.nodes.sklearn.definition import DATASETS

        with patch("package.nodes.sklearn.execute.sklearn_dataset") as load:
            field = editor_catalog()["dataset.Sklearn@1"]["params"]["dataset"]
        load.assert_not_called()
        self.assertEqual(field["options"], list(DATASETS))
        self.assertEqual(field["functions"].keys(), DATASETS.keys())
        self.assertIn("load_iris", field["functions"])

    def test_missing_labels_and_editable_defaults(self):
        spec = {
            "label": "示例",
            "category": "数据处理",
            "description": "输出两张表。",
            "inputs": {"data": "Frame"},
            "outputs": {"a": "Frame", "b": "Frame"},
            "outputLabels": {"a": "第一张表"},
            "params": {"columns": {"default": []}},
        }
        with patch(
            "package.nodes.editor.specifications", return_value=[("sample", spec)]
        ):
            entry = editor_catalog()["sample"]
        self.assertEqual(entry["inputLabels"], {"data": "输入"})
        self.assertEqual(entry["outputLabels"], {"a": "第一张表", "b": "输出 2"})
        entry["params"]["columns"]["default"].append("金额")
        self.assertEqual(spec["params"]["columns"]["default"], [])
