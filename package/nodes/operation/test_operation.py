"""逐个运行已登记的算法，检查输入边界、输出含义和行号。"""

from functools import wraps
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import polars as pl

from package.nodes.catalog import bind
from package.nodes.editor import editor_catalog
from package.runtime import steps as ml
from package.runtime.bundle import build_bundle
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError
from package.shared.rows import take_rows

from .definition import TYPE
from .estimators import _classes
from .registry import OPERATIONS, TASKS


@unittest.skipUnless(find_spec("sklearn"), "需要安装 sklearn")
class OperationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np

        rng = np.random.default_rng(42)
        y = np.repeat([0, 1], 24)
        cls.data = pl.DataFrame(
            {
                "a": rng.uniform(1, 2, len(y)) + 3 * y,
                "b": rng.uniform(1, 3, len(y)),
                "c": rng.uniform(1, 4, len(y)),
                "d": rng.uniform(1, 5, len(y)),
                "target": y,
            }
        )

    def test_supported_tasks_link_to_this_piece(self):
        fields = editor_catalog()["table.Fit@1"]["params"]
        families = {item["id"]: item for item in fields["task"]["families"]}
        links = fields["algorithm"]["searchCatalog"]["taskPieces"]
        for key in (
            "clustering",
            "reduction",
            "anomaly_detection",
            "density_estimation",
            "retrieval",
        ):
            self.assertEqual(families[key]["piece"], "算法处理")
            self.assertEqual(links[key], "算法处理")
        for name in OPERATIONS:
            self.assertEqual(links[name.lower()], "算法处理")
        self.assertNotIn("piece", families["detection"])

    @staticmethod
    def _images():
        from PIL import Image

        contents = BytesIO()
        Image.new("RGB", (24, 16), (255, 128, 0)).save(contents, format="PNG")
        return pl.DataFrame({"图片": [contents.getvalue()] * 2, "target": [0, 1]})

    def _run_declared_class(self, execute, data, method):
        # 记录实际构造的实例。保留原签名和所有 sklearn 调用，避免只验证菜单和表形状。
        from sklearn.utils.validation import check_is_fitted

        estimator = _classes()[method]
        instances = []

        @wraps(estimator)
        def record(**params):
            instance = estimator(**params)
            instances.append(instance)
            return instance

        with patch.dict(_classes(), {method: record}):
            result = execute(data, method=method)
        self.assertEqual(len(instances), 1)
        check_is_fitted(instances[0])
        return result

    def test_declared_methods_run_on_real_data(self):
        spec, execute = bind(TYPE)
        self.assertIs(ml.sklearn_operation, execute)
        self.assertEqual(ml.NAMES[TYPE], "sklearn_operation")
        self.assertEqual(set(TASKS), {op["task"] for op in OPERATIONS.values()})
        self.assertEqual(spec["params"]["method"]["options"], list(OPERATIONS))
        for method in OPERATIONS:
            with self.subTest(method=method):
                data = self.data
                if method in {"Isomap", "SpectralEmbedding"}:
                    data = data.drop("a")
                if method == "BernoulliRBM":
                    data = data.select(pl.all().exclude("target") / 5, "target")
                if method in {
                    "OneHotEncoder",
                    "OrdinalEncoder",
                    "TargetEncoder",
                    "LabelEncoder",
                    "LabelBinarizer",
                    "MultiLabelBinarizer",
                    "CountVectorizer",
                    "TfidfVectorizer",
                    "HashingVectorizer",
                    "DictVectorizer",
                    "FeatureHasher",
                }:
                    data = pl.DataFrame(
                        {"特征": ["蓝,绿", "红,蓝"] * 8, "target": [0, 1] * 8}
                    )
                if method == "PatchExtractor":
                    data = self._images()
                result = self._run_declared_class(execute, data, method)
                self.assertIsInstance(result, pl.DataFrame)
                self.assertTrue(result.height and result.width)

    def test_python_and_bundle(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {
                    "type": "dataset.File@1",
                    "params": {"file": "0123456789ab-表.csv"},
                },
                "group": {
                    "type": TYPE,
                    "inputs": {"data": "raw"},
                    "params": {"method": "KMeans", "kwargs": {"n_clusters": 3}},
                },
            },
        }
        source = generate_python(graph)
        self.assertIn("ml.sklearn_operation(", source)
        self.assertEqual(
            parse_python(source)["nodes"]["group"]["params"]["kwargs"],
            {"n_clusters": 3},
        )
        with TemporaryDirectory() as folder:
            output = build_bundle(graph, Path(folder))
            with ZipFile(Path(folder) / output["file"]) as archive:
                self.assertIn("package/nodes/operation/registry.py", archive.namelist())
                self.assertIn(b"scikit-learn", archive.read("requirements.txt"))

    def test_composition_respects_column_names(self):
        params = {
            "transformers": [
                {"method": "StandardScaler", "columns": ["b"]},
                {
                    "method": "MinMaxScaler",
                    "columns": ["a"],
                    "kwargs": {"feature_range": [1, 2]},
                },
            ]
        }
        output = ml.sklearn_operation(
            self.data, method="ColumnTransformer", kwargs=params
        )
        self.assertEqual(output.columns, ["step1__b", "step2__a", "target"])
        self.assertAlmostEqual(output["step1__b"].mean(), 0)
        self.assertAlmostEqual(output["step2__a"].min(), 1)
        params["transformers"][0]["columns"] = ["target"]
        with self.assertRaisesRegex(GmlError, "不能包含目标列"):
            ml.sklearn_operation(self.data, method="ColumnTransformer", kwargs=params)
        for config in (
            {"steps": ["StandardScaler", "sklearn.decomposition.PCA"]},
            {"steps": [{"method": "StandardScaler", "kwargs": {"memory": "cache"}}]},
            {"memory": "cache"},
        ):
            with self.subTest(config=config), self.assertRaises(GmlError):
                ml.sklearn_operation(self.data, method="Pipeline", kwargs=config)

    def test_search_and_limits(self):
        search = ml.sklearn_operation(
            self.data,
            method="GridSearchCV",
            kwargs={
                "estimator": "Ridge",
                "param_grid": {"alpha": [0.5, 10]},
            },
        )
        self.assertEqual(search["排名"].to_list(), [1, 2])
        self.assertIn("alpha", search["参数"][0])
        self.assertGreater(search["平均分"][0], search["平均分"][1])
        for config in (
            {"param_grid": {"C": list(range(257))}},
            {"param_grid": {"n_jobs": [-1]}},
            {"pre_dispatch": "2*n_jobs"},
            {"estimator": "os.system"},
        ):
            with self.subTest(config=config), self.assertRaises(GmlError):
                ml.sklearn_operation(self.data, method="GridSearchCV", kwargs=config)

    def test_image_rows_and_text_boundaries(self):
        result = ml.sklearn_operation(self._images(), method="PatchExtractor")
        self.assertEqual(result.shape, (4, 51))
        self.assertEqual(result["原行号"].to_list(), [1, 1, 2, 2])
        self.assertEqual(result["图块编号"].to_list(), [1, 2, 1, 2])
        self.assertEqual(result["target"].to_list(), [0, 0, 1, 1])
        self.assertEqual(result["像素_1"].to_list(), [1.0] * 4)
        data = pl.DataFrame({"文档": ["甲乙乙", "乙丙"]})
        counts = ml.sklearn_operation(data, method="CountVectorizer")
        self.assertEqual(counts["乙"].to_list(), [2, 1])
        for params in (
            {"input": "filename"},
            {"token_pattern": ".*"},
            {"ngram_range": [1, 1000000]},
        ):
            with self.subTest(params=params), self.assertRaises(GmlError):
                ml.sklearn_operation(data, method="CountVectorizer", kwargs=params)

    def test_categorical_encoding(self):
        data = pl.DataFrame({"标签": ["蓝,绿", "红，蓝", "绿"]})
        result = ml.sklearn_operation(data, method="MultiLabelBinarizer")
        self.assertEqual(result["标签_蓝"].to_list(), [1, 1, 0])
        self.assertEqual(result["标签_绿"].to_list(), [1, 0, 1])
        large = pl.DataFrame({"编号": range(5000)})
        with self.assertRaisesRegex(GmlError, "2000 万"):
            ml.sklearn_operation(large, method="OneHotEncoder")

    def test_missing_columns_are_bounded_and_distinct_from_infinity(self):
        data = pl.DataFrame({f"列{i}": [1.0, None, float("nan")] for i in range(7)})
        for method in ("PCA", "MinMaxScaler", "OneHotEncoder"):
            with self.subTest(method=method), self.assertRaises(GmlError) as caught:
                ml.sklearn_operation(data, method=method, exclude="列6")
            self.assertEqual(caught.exception.code, "MISSING_FEATURE_VALUES")
            details = caught.exception.details
            self.assertEqual(details["columnCount"], 6)
            self.assertEqual(len(details["missingColumns"]), 5)
            self.assertEqual(details["missingColumns"][0], {"name": "列0", "count": 2})
        self.assertFalse(
            ml.sklearn_operation(data, method="SimpleImputer").null_count().row(0)[0]
        )
        with self.assertRaisesRegex(GmlError, "无穷值") as caught:
            ml.sklearn_operation(
                pl.DataFrame({"单价": [float("inf"), 2]}), method="PCA"
            )
        self.assertNotEqual(caught.exception.code, "MISSING_FEATURE_VALUES")

    def test_numeric_features(self):
        data = pl.DataFrame({"值": [1, None, 3], "target": ["甲", "乙", "甲"]})
        result = ml.sklearn_operation(data, method="SimpleImputer")
        self.assertEqual(result["值"].to_list(), [1, 2, 3])
        scaled = ml.sklearn_operation(
            result, method="MinMaxScaler", kwargs={"feature_range": [-1, 1]}
        )
        self.assertEqual(scaled["值"].to_list(), [-1, 0, 1])
        self.assertTrue(scaled["target"].equals(data["target"]))
        squared = ml.sklearn_operation(
            scaled, method="FunctionTransformer", kwargs={"func": "square"}
        )
        self.assertEqual(squared["值"].to_list(), [1, 0, 1])
        for method, params in (
            ("FunctionTransformer", {"func": "__import__"}),
            ("SplineTransformer", {"degree": 1000000}),
            ("PolynomialFeatures", {"degree": 20}),
            ("RBFSampler", {"n_components": 10001}),
        ):
            with self.subTest(method=method), self.assertRaises(GmlError):
                ml.sklearn_operation(self.data, method=method, kwargs=params)

    def test_feature_columns_and_target(self):
        original = self.data.rename({"target": "类别"})
        result = ml.sklearn_operation(original, method="SelectKBest", target="类别")
        self.assertEqual(result.columns, ["a", "类别"])
        self.assertEqual(result.target, "类别")
        embedding = ml.sklearn_operation(result, method="PLSSVD")
        self.assertEqual(embedding.shape, (48, 2))
        self.assertTrue(embedding["类别"].equals(original["类别"]))
        with self.assertRaises(GmlError) as caught:
            ml.sklearn_operation(original, method="RFE")
        self.assertEqual(caught.exception.field, "target")

    def test_custom_selection_and_dictionary(self):
        result = ml.sklearn_operation(
            self.data,
            method="RFE",
            kwargs={
                "estimator": "Ridge",
                "estimator_params": {"alpha": 2},
                "n_features_to_select": 1,
            },
        )
        self.assertEqual(result.columns, ["a", "target"])
        for dictionary in ([[1, 0, 0, 0]], [[1, 0]]):
            kwargs = {"dictionary": dictionary}
            if len(dictionary[0]) == 4:
                features = ml.sklearn_operation(
                    self.data, method="SparseCoder", kwargs=kwargs
                )
                self.assertEqual(features.shape, (48, 2))
            else:
                with self.assertRaisesRegex(GmlError, "字典"):
                    ml.sklearn_operation(self.data, method="SparseCoder", kwargs=kwargs)

    def test_clustering_and_outliers(self):
        result = ml.sklearn_operation(self.data, kwargs={"n_clusters": 3})
        self.assertEqual(result["簇编号"].n_unique(), 3)
        self.assertNotIn("簇编号", self.data)
        for name in ("IsolationForest", "LocalOutlierFactor"):
            outliers = ml.sklearn_operation(self.data, method=name)
            self.assertTrue(outliers["是否异常"].equals(outliers["异常分数"] > 0))

    def test_targets_and_source_rows(self):
        part = take_rows(self.data, [0, 4, 7, 10], columns=self.data.columns)
        result = ml.sklearn_operation(part, method="NearestNeighbors")
        self.assertEqual(set(result["原行号"]), {1, 5, 8, 11})
        self.assertFalse((result["原行号"] == result["近邻行号"]).any())
        part.target = "b"
        matrix = ml.sklearn_operation(
            part, method="EmpiricalCovariance", exclude="target,c"
        )
        self.assertEqual(matrix.columns, ["特征", "a", "d"])
        matrix = ml.sklearn_operation(self.data, method="OAS")
        self.assertEqual(matrix.width, self.data.width)

    def test_rejects_unknown_classes_unsafe_params_and_large_graphs(self):
        for arguments in (
            {"method": "os.system"},
            {"kwargs": {"init": print}},
            {"kwargs": {"typo": 1}},
            {"method": "PCA", "kwargs": {"n_components": 10001}},
            {"method": "NearestNeighbors", "kwargs": {"n_neighbors": 48}},
            {"method": "GaussianMixture", "kwargs": {"n_components": 49}},
            {"kwargs": {"n_clusters": 0}},
            {"method": "AgglomerativeClustering", "kwargs": {"memory": "cache"}},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(GmlError):
                ml.sklearn_operation(self.data, **arguments)
        with self.assertRaisesRegex(GmlError, "2000 万"):
            ml.sklearn_operation(
                pl.DataFrame({"x": range(5000)}), method="RadiusNeighborsTransformer"
            )
        with self.assertRaisesRegex(GmlError, "同名列"):
            ml.sklearn_operation(self.data.rename({"a": "簇编号"}))
