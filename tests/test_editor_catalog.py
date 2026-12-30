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
        self.assertNotIn("table.SklearnOperation@1", catalog)
        families = catalog["table.Fit@1"]["params"]["task"]["families"]
        self.assertFalse(any(item.get("piece") == "算法处理" for item in families))
        models = catalog["table.Fit@1"]["params"]["algorithm"]["estimators"]
        self.assertEqual(
            set(models),
            {"NaiveForecaster", "SeasonalNaiveForecaster", "DriftForecaster"},
        )
        self.assertEqual({model["provider"] for model in models.values()}, {"gml"})
        self.assertEqual(catalog["dataset.File@1"]["params"]["file"]["kind"], "file")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_algorithms_keep_shortcuts_and_filter_by_table_support(self):
        field = editor_catalog()["table.Fit@1"]["params"]["algorithm"]
        models = field["estimators"]
        self.assertEqual(field["options"], ["linear", "tree", "forest", *models])
        forest = models["RandomForestClassifier"]
        self.assertEqual(forest["task"], "classification")
        catalog = field["searchCatalog"]
        self.assertEqual(catalog["providers"][forest["provider"]], "scikit-learn")
        self.assertEqual(forest["modalities"], ["tabular"])
        self.assertEqual(forest["tasks"], ["binary", "multiclass", "multilabel"])
        self.assertEqual(catalog["execution"]["forecasting"], "forecasting")
        seasonal = models["SeasonalNaiveForecaster"]
        self.assertEqual(seasonal["modalities"], ["time_series"])
        self.assertEqual(seasonal["fields"]["period"]["default"], 7)
        quantile = models["QuantileRegressor"]
        self.assertEqual(quantile["tasks"], ["regression", "quantile"])
        self.assertEqual(
            field["shortcuts"]["quantile"], {"linear": "QuantileRegressor"}
        )
        for model in models.values():
            self.assertIn(model["provider"], catalog["providers"])
            self.assertIn(model["learningMode"], catalog["learningModes"])
            self.assertTrue(set(model["modalities"]) <= catalog["modalities"].keys())
            # 登记的主任务必须可用。同一算法还可以支持其他执行方式。
            executions = {catalog["execution"][task] for task in model["tasks"]}
            self.assertIn(model["task"], executions)
            self.assertNotIn(None, executions)
            for task in model["tasks"]:
                self.assertTrue(catalog["tasks"][task])
        self.assertIn("rf", forest["aliases"])
        self.assertTrue(forest["maxDepth"])
        self.assertEqual(models["Ridge"]["task"], "regression")
        self.assertEqual(models["Ridge"]["tasks"], ["regression", "multioutput"])
        self.assertEqual(
            field["shortcuts"]["multioutput"], field["shortcuts"]["regression"]
        )
        self.assertEqual(field["optionLabels"]["Ridge"], "岭回归")
        self.assertFalse(models["Ridge"]["maxDepth"])
        for name in ("PassiveAggressiveClassifier", "PassiveAggressiveRegressor"):
            self.assertNotIn(name, models)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_model_fields_follow_installed_defaults_and_constraints(self):
        from package.shared.estimators import estimators

        field = editor_catalog()["table.Fit@1"]["params"]["algorithm"]
        models = field["estimators"]
        self.assertEqual(
            field["shortcuts"]["classification"]["linear"], "LogisticRegression"
        )
        self.assertEqual(field["linearIterations"], 1000)
        for name, spec in estimators().items():
            model = spec.execution.create(
                spec, algorithm=name, seed=42, max_depth=6, kwargs={}
            )
            defaults = model.get_params(deep=False)
            if "second_model" in spec.parameters:
                defaults.update(
                    {key: type(base).__name__ for key, base in model.estimators}
                )
            elif "base_model" in spec.parameters:
                defaults["base_model"] = type(model.estimator).__name__
            fields = models[name]["fields"]
            with self.subTest(model=name):
                self.assertTrue(fields)
                self.assertFalse(
                    {"random_state", "max_depth", "estimator"} & fields.keys()
                )
                for key, control in fields.items():
                    self.assertEqual(
                        control["default"], json.loads(json.dumps(defaults[key]))
                    )
                    self.assertNotIn("precomputed", control.get("choices", []))

        svc = models["NuSVC"]["fields"]
        self.assertEqual(svc["kernel"]["choices"], ["linear", "poly", "rbf", "sigmoid"])
        self.assertEqual(svc["gamma"]["choices"], ["auto", "scale"])
        self.assertEqual(svc["gamma"]["number"], "float")
        self.assertEqual(svc["probability"]["choices"], [False, True])
        self.assertTrue(svc["nu"]["minOpen"])
        self.assertEqual((svc["nu"]["min"], svc["nu"]["max"]), (0, 1))
        self.assertEqual(svc["max_iter"]["min"], -1)
        self.assertNotIn("kernel", models["GaussianProcessRegressor"]["fields"])
        self.assertTrue(models["MLPClassifier"]["fields"]["hidden_layer_sizes"]["list"])
        self.assertTrue(
            models["RandomForestRegressor"]["fields"]["max_features"]["defaultFraction"]
        )
        self.assertNotIn(
            "choices", models["KNeighborsClassifier"]["fields"]["n_neighbors"]
        )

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
