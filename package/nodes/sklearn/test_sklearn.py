"""只调用本地数据集，以模拟函数检查联网入口。"""

import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

if find_spec("sklearn") is None:
    raise unittest.SkipTest("未安装 sklearn 可选依赖，跳过数据集测试")

import numpy as np
from polars.testing import assert_frame_equal
from scipy.sparse import csr_matrix
from sklearn import datasets

from package.shared._error import GmlError

from .definition import DATASETS, SPEC, TYPE, discover
from .execute import sklearn_dataset
from .preview import preview
from .table import as_table


class DatasetTests(unittest.TestCase):
    def test_discover_without_calling(self):
        def make_new(*, size=10):
            raise AssertionError("发现函数时不能执行它")

        module = SimpleNamespace(__all__=["make_new", "fetch_file"], make_new=make_new)
        self.assertEqual(discover(module), {"make_new": make_new})
        self.assertEqual(TYPE, "dataset.Sklearn@1")
        functions = SPEC["params"]["dataset"]["functions"]
        self.assertEqual(functions.keys(), DATASETS.keys())
        self.assertTrue(
            {n for n in datasets.__all__ if n.startswith("make_")} <= functions.keys()
        )
        json.dumps(SPEC, allow_nan=False)

    def test_iris_matches_sklearn(self):
        original = datasets.load_iris()
        frame = sklearn_dataset()
        self.assertEqual(frame.columns, [*original.feature_names, "target"])
        page = preview(frame, offset=148, limit=5)
        self.assertEqual((page["total"], len(page["rows"])), (150, 2))
        json.dumps(page, allow_nan=False)
        np.testing.assert_array_equal(
            frame.to_numpy(), np.column_stack([original.data, original.target])
        )

    def test_multiple_targets_and_pandas(self):
        frame = sklearn_dataset(dataset="load_linnerud")
        self.assertEqual(frame.columns[-3:], ["target", "Waist", "Pulse"])
        kwargs = {"return_X_y": True, "as_frame": True}
        assert_frame_equal(
            frame, sklearn_dataset(dataset="load_linnerud", kwargs=kwargs)
        )

    def test_recipe_roundtrip_and_tuple_parameters(self):
        params = {
            "dataset": "make_moons",
            "kwargs": {"n_samples": [9, 7], "random_state": 2},
        }
        frame = sklearn_dataset(**json.loads(json.dumps(params)))
        expected = datasets.make_moons(n_samples=(9, 7), random_state=2)
        np.testing.assert_array_equal(frame.to_numpy(), np.column_stack(expected))
        self.assertEqual(params["kwargs"]["n_samples"], [9, 7])

    def test_metadata_is_not_target(self):
        options = {"shape": [20, 8], "n_clusters": 2, "random_state": 3}
        frame = sklearn_dataset(dataset="make_biclusters", kwargs=options)
        self.assertEqual(frame.shape, (20, 8))
        reg = datasets.make_regression(
            n_samples=1, n_targets=2, n_features=5, coef=True
        )
        self.assertEqual(as_table(reg).shape, (1, 7))

    def test_reject_invalid_calls_before_fetch(self):
        with patch.dict(DATASETS, fetch_openml=Mock()) as registry:
            for name, kwargs, hint in (
                ("load_files", {}, "请选择"),
                ("fetch_file", {}, "请选择"),
                ("__import__", {}, "请选择"),
                ("load_digits", {"n_clas": 3}, "n_clas"),
                ("make_spd_matrix", {}, "n_dim"),
                ("make_blobs", {"centers": [float("inf")]}, "有限"),
                ("fetch_openml", {"data_home": "其他"}, "data_home"),
                ("fetch_openml", {"name": "目录/file.csv"}, "name"),
                (
                    "fetch_openml",
                    {"name": "test", "read_csv_kwargs": {}},
                    "read_csv_kwargs",
                ),
                ("fetch_openml", {"data_id": 4, "name": "a"}, "二选一"),
            ):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, hint):
                    sklearn_dataset(dataset=name, kwargs=kwargs)
            registry["fetch_openml"].assert_not_called()

    def test_fetch_passes_original_options(self):
        fake = Mock(return_value=datasets.load_iris())
        with patch.dict(DATASETS, fetch_openml=fake):
            frame = sklearn_dataset(dataset="fetch_openml", kwargs={"data_id": 4})
        fake.assert_called_once_with(data_id=4)
        self.assertEqual(frame.shape, (150, 5))

    def test_argument_errors_point_to_the_field(self):
        with self.assertRaisesRegex(GmlError, "n_class") as typo:
            sklearn_dataset(dataset="load_digits", kwargs={"n_clas": 3})
        self.assertEqual(typo.exception.field, "kwargs.n_clas")
        with self.assertRaisesRegex(GmlError, "至少 4") as count:
            sklearn_dataset(
                dataset="make_sparse_uncorrelated", kwargs={"n_features": 3}
            )
        self.assertEqual(count.exception.field, "kwargs.n_features")
        self.assertEqual(count.exception.details["minimum"], 4)
        table = sklearn_dataset(
            dataset="make_sparse_uncorrelated", kwargs={"n_features": 4}
        )
        self.assertEqual(table.width, 5)

    def test_download_error_keeps_the_cause_out_of_the_message(self):
        cause = OSError("cache error /private/location")
        with patch.dict(DATASETS, fetch_openml=Mock(side_effect=cause)):
            with self.assertRaisesRegex(GmlError, "网络") as failure:
                sklearn_dataset(dataset="fetch_openml", kwargs={"data_id": 4})
        self.assertIs(failure.exception.__cause__, cause)
        self.assertNotIn("private", json.dumps(failure.exception.to_dict()))

    def test_invalid_text_has_an_encoding_hint(self):
        with self.assertRaisesRegex(GmlError, "UTF-8") as failure:
            as_table(np.array([b"\xff"]))
        self.assertIsInstance(failure.exception.__cause__, UnicodeDecodeError)

    def test_sparse_limit_before_allocation_and_row_mismatch(self):
        matrix = csr_matrix((30_000, 1000))
        with patch.object(matrix, "toarray", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "稀疏矩阵"):
                as_table(matrix)
        with self.assertRaisesRegex(ValueError, "目标有 3 行") as failure:
            as_table((np.zeros((2, 2)), np.zeros(3)))
        self.assertEqual(failure.exception.code, "ROW_COUNT_MISMATCH")
        self.assertEqual(failure.exception.details, {"inputRows": 2, "targetRows": 3})
