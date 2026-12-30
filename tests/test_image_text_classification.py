"""用两种颜色和两种商品名称验证图文分类。"""

from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.training import train
from tests.test_image_classification import _image


@unittest.skipUnless(
    find_spec("sklearn") and find_spec("PIL"), "需要 sklearn 和 Pillow"
)
class ImageTextClassificationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "图片": [_image("red")] * 2 + [_image("blue")] * 2,
                "文本": ["运动鞋", "遮阳帽"] * 2,
                "类别": ["红鞋", "红帽", "蓝鞋", "蓝帽"],
                "文件名": ["红鞋.png", "红帽.png", "蓝鞋.png", "蓝帽.png"],
            }
        )
        self.data = pl.concat([self.data] * 4)
        self.params = dict(
            task="image_text_classification",
            image_column="图片",
            text_column="文本",
            target="类别",
        )

    def test_both_inputs_determine_predictions_after_save(self):
        red = _image("red", size=(9, 16))
        blue = _image("blue", size=(9, 16))
        valid = pl.DataFrame(
            {
                "图片": [blue, blue, red, red],
                "文本": ["遮阳帽", "运动鞋", "运动鞋", "遮阳帽"],
                "类别": ["蓝帽", "蓝鞋", "红鞋", "红帽"],
            }
        )
        result = train(self.data, other=valid, **self.params)
        self.assertEqual(result.model_id, "PixelTfidfLogisticRegression")
        self.assertEqual(result.requested_task, "image_text_classification")
        self.assertEqual(result.task, "classification")
        rows = result.predictions
        self.assertEqual(rows["预测值"].to_list(), valid["类别"].to_list())
        self.assertEqual(rows["实际值"].to_list(), valid["类别"].to_list())
        with TemporaryDirectory() as folder:
            model = load_model(save_model(result.fitted, directory=folder))
            features = valid.select("文本", "图片")
            self.assertTrue(infer_table(features, model).equals(rows.drop("实际值")))
            for name in features.columns:
                with self.subTest(missing=name), self.assertRaises(GmlError):
                    infer_table(features.drop(name), model)

    def test_multiclass_accepts_both_input_orders_and_preserves_them_in_folds(self):
        expected = train(self.data, oof_folds=2, **self.params)
        params = {**self.params, "task": "multiclass"}
        for inputs in (["image", "text"], ["text", "image"]):
            with self.subTest(inputs=inputs):
                result = train(self.data, oof_folds=2, modalities=inputs, **params)
                self.assertEqual(result.modalities, ("image", "text"))
                self.assertTrue(result.predictions.equals(expected.predictions))

    def test_folds_keep_image_text_pairs_in_order(self):
        rows = train(self.data, oof_folds=2, **self.params).predictions
        self.assertEqual(rows["原行号"].to_list(), list(range(1, len(self.data) + 1)))
        self.assertEqual(rows["折号"].n_unique(), 2)
        self.assertEqual(rows["预测值"].to_list(), self.data["类别"].to_list())

    def test_image_text_and_target_must_be_distinct(self):
        for key, name in (
            ("image_column", "类别"),
            ("text_column", "类别"),
            ("text_column", "图片"),
        ):
            with self.subTest(key=key, name=name), self.assertRaises(GmlError):
                train(self.data, **{**self.params, key: name})

    def test_validation_requires_both_inputs(self):
        for name in ("图片", "文本"):
            with self.subTest(missing=name), self.assertRaises(GmlError) as error:
                train(self.data, other=self.data.drop(name), **self.params)
            self.assertEqual(error.exception.port, "other")
