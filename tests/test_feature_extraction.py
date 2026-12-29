"""独立提取图文特征，检查训练、分折和新数据共用的处理规则。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.extract.execute import extract_features
from package.nodes.infer.execute import infer_table
from package.nodes.prepare.execute import prepare_table
from package.nodes.split.execute import split_table
from package.runtime.artifacts import load_model, save_model
from package.runtime.engine import WorkflowSession
from package.shared._error import GmlError
from package.shared.training import train
from tests.test_image_classification import _image


@unittest.skipUnless(
    find_spec("sklearn") and find_spec("PIL"), "需要 sklearn 和 Pillow"
)
class FeatureExtractionTests(unittest.TestCase):
    def test_unlabeled_text_outputs_share_one_vocabulary(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.File@1", "params": {"file": "留言.csv"}},
                "features": {
                    "type": "table.ExtractFeatures@1",
                    "inputs": {"data": "raw"},
                    "params": {"text_column": "留言"},
                },
            },
        }
        with TemporaryDirectory() as folder:
            Path(folder, "留言.csv").write_text(
                "留言,编号\n甲乙,1\n甲,2\n", encoding="utf-8"
            )
            session = WorkflowSession(directory=folder)
            prepared = session.run(graph, target="features.prepared")
            table = session.run(graph, target="features.train")
            rules = session.run(graph, target="features.rules")
        self.assertEqual(prepared.target, "")
        self.assertTrue(table.equals(prepared.train))
        self.assertEqual(table.shape, (2, 3))  # 甲、乙和甲乙
        self.assertTrue(all(name.startswith("文本_") for name in table.columns))
        unseen = rules.transform(pl.DataFrame({"留言": ["丙"]}))
        self.assertEqual(unseen.columns, table.columns)
        self.assertEqual(unseen.row(0), (0, 0, 0))

    def test_text_width_is_bounded_and_names_do_not_hide_features(self):
        data = pl.DataFrame({"内容": ["甲", "乙"], "文本_甲": [10, 20]})
        features = extract_features(data, text_column="内容", target="文本_甲")
        self.assertNotIn("文本_甲", features.train.columns)
        self.assertEqual(prepare_table(features).train.width, 2)
        long_text = "".join(chr(0x4E00 + i) for i in range(600))
        wide = extract_features(pl.DataFrame({"内容": [long_text]}), text_column="内容")
        self.assertEqual(wide.train.width, 512)

    def test_image_only_yields_numeric_pixels(self):
        data = pl.DataFrame({"色卡": [_image("black"), _image("white")]})
        pixels = extract_features(data, image_column="色卡").train
        self.assertEqual(pixels.shape, (2, 768))
        self.assertEqual(set(pixels.row(0)), {0})
        self.assertEqual(set(pixels.row(1)), {1})

    def test_table_classifier_keeps_both_inputs_after_save(self):
        data = pl.DataFrame(
            {
                "色卡": ([_image("red")] * 2 + [_image("blue")] * 2) * 4,
                "名称": ["鞋", "帽"] * 8,
                "类别": ["红鞋", "红帽", "蓝鞋", "蓝帽"] * 4,
            }
        )
        cut = split_table(data, target="类别", task="classification", test_size=0.25)
        features = extract_features(
            cut.first, cut.second, image_column="色卡", text_column="名称"
        )
        self.assertEqual(features.target, "类别")
        self.assertEqual(features.train.width, 768 + 2)
        self.assertEqual(features.valid.columns, features.train.columns)
        result = train(features, algorithm="DecisionTreeClassifier", max_depth=2)
        self.assertEqual(result.model.max_depth, 2)
        self.assertEqual(
            result.predictions["预测值"].to_list(), cut.second["类别"].to_list()
        )
        with TemporaryDirectory() as folder:
            model = load_model(save_model(result.fitted, directory=folder))
            rows = infer_table(cut.second.select("名称", "色卡"), model)
        self.assertEqual(rows["预测值"].to_list(), cut.second["类别"].to_list())

    def test_refit_learns_words_from_training_rows_only(self):
        data = pl.DataFrame({"名称": list("甲乙丙丁戊己"), "价格": range(6)})
        features = extract_features(data, text_column="名称", target="价格")
        result = train(features, task="regression", algorithm="Ridge")
        fold = result.refit(data.head(4), data.tail(2))
        self.assertEqual(features.train.width, 6)
        self.assertEqual(fold.prepared.train.width, 4)
        self.assertEqual(fold.prepared.valid.rows(), [(0, 0, 0, 0)] * 2)

    def test_requires_distinct_inputs_and_matching_validation_columns(self):
        data = pl.DataFrame({"名称": ["鞋"], "色卡": [_image("red")]})
        for params in (
            {},
            {"text_column": "名称", "target": "名称"},
            {"text_column": "名称", "target": ["色卡", "名称"]},
            {"image_column": "色卡", "text_column": "色卡"},
        ):
            with self.subTest(params=params), self.assertRaises(GmlError):
                extract_features(data, **params)
        with self.assertRaises(GmlError) as error:
            extract_features(
                data, data.drop("名称"), image_column="色卡", text_column="名称"
            )
        self.assertEqual(error.exception.port, "other")
