"""用一列原始留言训练、验证和复用文本分类模型。"""

from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.preprocessing import prepare
from package.shared.training import train


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class TextClassificationTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "留言": [
                    "快递慢",
                    "申请退款",
                    "快递到哪了",
                    "退款到账",
                    "查快递",
                    "要退款",
                ],
                "类别": ["物流", "售后"] * 3,
                "备注": ["物流", "售后"] * 3,
            }
        )
        self.params = dict(
            task="text_classification", target="类别", text_column="留言"
        )

    def test_only_selected_text_is_needed_after_save(self):
        valid = pl.DataFrame({"留言": ["想退款", "快递呢"], "类别": ["售后", "物流"]})
        result = train(self.data, other=valid, **self.params)
        self.assertEqual(result.model_id, "TfidfLogisticRegression")
        self.assertEqual(result.requested_task, "text_classification")
        self.assertEqual(result.task, "classification")
        rows = result.predictions
        self.assertEqual(rows["预测值"].to_list(), ["售后", "物流"])
        self.assertEqual(rows["实际值"].to_list(), valid["类别"].to_list())
        self.assertEqual(rows["原行号"].to_list(), [1, 2])
        for total in rows["概率_物流"] + rows["概率_售后"]:
            self.assertAlmostEqual(total, 1)
        with TemporaryDirectory() as folder:
            saved = load_model(save_model(result.fitted, directory=folder))
            predicted = infer_table(valid.select("留言"), saved)
            self.assertTrue(predicted.equals(rows.drop("实际值")))

    def test_text_column_name_is_literal(self):
        # 列名即使是通配符，也不能把目标列一起送进模型。
        data = self.data.rename({"留言": "*"})
        result = train(data, task="text_classification", target="类别", text_column="*")
        self.assertEqual(result.prepared.train.columns, ["*"])

    def test_refit_learns_vocabulary_from_raw_training_rows_only(self):
        definition = define_model(algorithm="TfidfLogisticRegression", kwargs={"C": 2})
        result = train(prepare(self.data, target="类别"), definition, **self.params)
        # 「慢」只出现在第一行。留出这一行后，添加该字不再改变词频向量。
        probe = pl.DataFrame({"留言": ["快递", "快递慢"]})
        original = infer_table(probe, result.fitted)["概率_物流"]
        self.assertNotAlmostEqual(original[0], original[1])
        fold = result.refit(self.data.slice(1), probe)
        probabilities = fold.predictions["概率_物流"]
        self.assertAlmostEqual(probabilities[0], probabilities[1])
        self.assertGreater(probabilities[0], 0.5)

    def test_binary_with_text_matches_existing_files(self):
        original = train(self.data, oof_folds=2, **self.params)
        params = {**self.params, "task": "binary", "modalities": ["text"]}
        result = train(self.data, oof_folds=2, **params)
        self.assertTrue(result.predictions.equals(original.predictions))
        with self.assertRaisesRegex(GmlError, "至少有 3 个"):
            train(self.data, **{**params, "task": "multiclass"})

    def test_fold_predictions_keep_rows_and_labels(self):
        more = pl.DataFrame(
            {"留言": ["开发票", "发票呢", "要发票"], "类别": ["财务"] * 3}
        )
        data = self.data.drop("备注").vstack(more)
        rows = train(data, oof_folds=3, **self.params).predictions
        self.assertIn("概率_财务", rows.columns)
        self.assertEqual(rows["原行号"].to_list(), list(range(1, 10)))
        self.assertEqual(rows["实际值"].to_list(), data["类别"].to_list())
        self.assertEqual(rows["折号"].n_unique(), 3)

    def test_invalid_columns_and_values_identify_the_input(self):
        for name in ("", "不存在", "类别"):
            with self.subTest(name=name), self.assertRaises(GmlError) as error:
                train(self.data, **{**self.params, "text_column": name})
            self.assertEqual(error.exception.field, "text_column")
        for value in (None, " \t", 9):
            bad = self.data.with_columns(pl.lit(value).alias("留言"))
            with self.subTest(value=value), self.assertRaisesRegex(GmlError, "留言"):
                train(bad, **self.params)
        with self.assertRaises(GmlError) as error:
            train(self.data, other=self.data.drop("留言"), **self.params)
        self.assertEqual(error.exception.port, "other")
        model = train(self.data, **self.params).fitted
        with self.assertRaises(GmlError) as error:
            infer_table(self.data.drop("留言"), model)
        self.assertEqual(error.exception.port, "data")

    def test_incompatible_definition_points_to_model_input(self):
        with self.assertRaises(GmlError) as error:
            train(self.data, define_model(algorithm="forest"), **self.params)
        self.assertEqual(error.exception.port, "definition")
