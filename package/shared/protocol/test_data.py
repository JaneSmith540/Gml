"""数据按结构接线，声明和识别过程都不改写数据。"""

from importlib.util import find_spec
import json
import unittest

from .data import Data
from package.shared._error import GmlError


class DataTests(unittest.TestCase):
    def test_scalar_and_port_serialization(self):
        for value in (0, 3.5, "分类", True):
            self.assertEqual(Data.from_object(value), Data("Scalar"))
        self.assertEqual(
            json.loads(json.dumps(Data("Table").to_dict())),
            {"kind": "Data", "format": "Table"},
        )
        self.assertFalse(Data("Table").accepts(Data("Matrix")))

    def test_custom_type_is_local(self):
        class Image:
            pass

        photo = Image()
        self.assertEqual(
            Data.from_object(photo, formats={Image: "Image"}), Data("Image")
        )
        with self.assertRaises(GmlError) as caught:
            Data.from_object(photo)
        self.assertEqual(caught.exception.code, "UNKNOWN_DATA_FORMAT")
        for name in ("", " Table ", None, "abc\ndef"):
            with self.subTest(name=name), self.assertRaises(GmlError):
                Data(name)

    @unittest.skipUnless(find_spec("polars"), "需要 Polars")
    def test_table_roles_and_subclasses(self):
        import polars as pl
        from package.shared.rows import DataSlice

        table = pl.DataFrame({"样本": [1]})
        for item in (table, DataSlice(table), pl.DataFrame({"预测值": [1]})):
            self.assertTrue(Data("Table").accepts(Data.from_object(item)))

    @unittest.skipUnless(find_spec("numpy"), "需要 NumPy")
    def test_number_matrix_and_unrecognized_vector(self):
        import numpy as np

        self.assertEqual(Data.from_object(np.array(3)), Data("Scalar"))
        self.assertEqual(Data.from_object(np.zeros((2, 1))), Data("Matrix"))
        with self.assertRaises(GmlError):
            Data.from_object(np.zeros(2))

    @unittest.skipUnless(find_spec("scipy"), "需要 SciPy")
    def test_sparse_matrix_without_densifying(self):
        from scipy.sparse import csr_matrix

        value = csr_matrix((2, 1000000))
        self.assertEqual(Data.from_object(value), Data("SparseMatrix"))
        self.assertEqual(value.nnz, 0)
