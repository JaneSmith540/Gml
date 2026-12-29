"""用纯色色块核对图像分类、逐折预测和模型复用。"""

from importlib.util import find_spec
from io import BytesIO
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.training import train


def _image(color, fmt="PNG", size=(12, 8)):
    from PIL import Image

    data = BytesIO()
    Image.new("RGB", size, color).save(data, format=fmt)
    return data.getvalue()


@unittest.skipUnless(
    find_spec("sklearn") and find_spec("PIL"), "需要 sklearn 和 Pillow"
)
class ImageClassificationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "图片": [
                    _image(c, fmt) for fmt in ("PNG", "JPEG") for c in ("red", "blue")
                ],
                "类别": ["红", "蓝"] * 2,
                "文件名": ["红/甲.png", "蓝/甲.png", "红/乙.jpg", "蓝/乙.jpg"],
            }
        )
        self.params = dict(
            task="image_classification", image_column="图片", target="类别"
        )

    def test_only_image_bytes_are_needed_after_save(self):
        valid = pl.DataFrame(
            {
                "图片": [_image("navy", "JPEG", (9, 16)), _image("firebrick")],
                "类别": ["蓝", "红"],
            }
        )
        result = train(self.data, other=valid, **self.params)
        self.assertEqual(result.model_id, "PixelLogisticRegression")
        self.assertEqual(result.task, "classification")
        rows = result.predictions
        self.assertEqual(rows["预测值"].to_list(), ["蓝", "红"])
        self.assertEqual(rows["实际值"].to_list(), ["蓝", "红"])
        for total in rows["概率_蓝"] + rows["概率_红"]:
            self.assertAlmostEqual(total, 1)
        with TemporaryDirectory() as folder:
            model = load_model(save_model(result.fitted, directory=folder))
            predicted = infer_table(valid.select("图片"), model)
            self.assertTrue(predicted.equals(rows.drop("实际值")))

    def test_folds_preserve_images_and_row_order(self):
        rows = train(self.data, oof_folds=2, **self.params).predictions
        self.assertEqual(rows["原行号"].to_list(), [1, 2, 3, 4])
        self.assertEqual(rows["折号"].n_unique(), 2)
        self.assertEqual(rows["预测值"].to_list(), self.data["类别"].to_list())

    def test_invalid_image_column_and_contents(self):
        for name in ("", "不存在", "类别"):
            with self.subTest(name=name), self.assertRaises(GmlError) as error:
                train(self.data, **{**self.params, "image_column": name})
            self.assertEqual(error.exception.field, "image_column")
        for value in (None, b"", b"broken", "a.png", _image("red", "BMP")):
            bad = self.data.with_columns(pl.lit(value).alias("图片"))
            with self.subTest(value=value), self.assertRaises(GmlError) as error:
                train(bad, **self.params)
            self.assertEqual(error.exception.port, "data")
        with self.assertRaises(GmlError) as error:
            train(self.data, other=self.data.drop("图片"), **self.params)
        self.assertEqual(error.exception.port, "other")
