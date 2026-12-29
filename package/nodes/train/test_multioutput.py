"""多目标回归的选列、训练及逐折预测。"""

from importlib.util import find_spec
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.infer.execute import infer_table
from package.nodes.predict.execute import predict_table
from package.shared._error import GmlError
from package.shared.preprocessing import prepare

from .execute import fit_table
from .preview import preview


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class MultioutputTrainTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.DataFrame(
            {
                "x": range(12),
                "甲": [2 * i + 1 for i in range(12)],
                "乙": [0.5 - i for i in range(12)],
            }
        )
        self.targets = ["乙", "甲"]

    def test_definition_and_refit_match_joint_regression(self):
        import numpy as np
        from sklearn.linear_model import Ridge

        definition = define_model(algorithm="Ridge", kwargs={"alpha": 3.5})
        prep = prepare(self.data.head(8), self.data.tail(4), target=self.targets)
        result = fit_table(prep, definition, task="multioutput")
        self.assertNotIn("predictions", vars(result))
        self.assertIn("2 个目标", preview(result)["summary"])
        other = result.refit(self.data.tail(9), self.data.head(3))
        self.assertIsNot(other.model, result.model)
        for run in (result, other):
            features = run.prepared
            self.assertEqual(features.train.columns, ["x"])
            expected = Ridge(alpha=3.5).fit(
                features.train.to_numpy(), features.data[self.targets].to_numpy()
            )
            table = run.predictions
            self.assertIs(predict_table(table), table)
            self.assertEqual(
                table.columns, ["原行号", "实际_乙", "实际_甲", "预测_乙", "预测_甲"]
            )
            np.testing.assert_allclose(
                table[["预测_乙", "预测_甲"]].to_numpy(),
                expected.predict(features.valid.to_numpy()),
            )

    def test_single_table_refits_all_folds_without_reordering_targets(self):
        import numpy as np

        run = fit_table(self.data, target=self.targets, task="multioutput", oof_folds=3)
        table = run.predictions
        self.assertEqual(run.model_id, "LinearRegression")
        self.assertEqual(table.labels, tuple(self.targets))
        self.assertEqual(table.task, "multioutput")
        self.assertEqual(table["原行号"].to_list(), list(range(1, 13)))
        self.assertEqual(table["折号"].n_unique(), 3)
        for name in self.targets:
            self.assertEqual(table[f"实际_{name}"].to_list(), self.data[name].to_list())
            np.testing.assert_allclose(table[f"预测_{name}"], self.data[name])

    def test_validation_needs_all_targets_but_new_rows_need_none(self):
        new = pl.DataFrame({"x": [1, 2], "编号": ["乙", "甲"]})
        run = fit_table(
            prepare(self.data, new, target=self.targets), task="multioutput"
        )
        self.assertEqual(run.predictions.columns, ["原行号", "预测_乙", "预测_甲"])
        prediction = infer_table(new, run.fitted, id_column="编号")
        self.assertEqual(prediction["编号"].to_list(), ["乙", "甲"])
        with self.assertRaisesRegex(GmlError, "重名"):
            infer_table(new.rename({"编号": "预测_乙"}), run, id_column="预测_乙")
        partial = new.with_columns(pl.lit(0).alias("甲"))
        invalid = partial.with_columns(pl.lit(float("inf")).alias("乙"))
        for frame in (partial, invalid):
            with (
                self.subTest(columns=frame.columns),
                self.assertRaisesRegex(GmlError, "乙"),
            ):
                run.refit(self.data, frame).predictions

    def test_rejects_invalid_targets_and_single_output_model(self):
        with self.assertRaisesRegex(GmlError, "至少两个"):
            fit_table(self.data, target="甲", task="multioutput")
        for value in (None, True, "1", float("nan"), float("inf")):
            data = self.data.with_columns(pl.lit(value).alias("甲"))
            with self.subTest(value=value), self.assertRaisesRegex(GmlError, "甲"):
                fit_table(data, task="multioutput", target=self.targets)
        with self.assertRaisesRegex(GmlError, "多目标回归"):
            fit_table(self.data, target=self.targets)
        with self.assertRaisesRegex(GmlError, "多目标回归") as error:
            fit_table(
                self.data,
                define_model(algorithm="SVR"),
                target=self.targets,
                task="multioutput",
            )
        self.assertEqual(error.exception.port, "definition")

    def test_single_feature_reports_the_relevant_model_constraint(self):
        features = prepare(self.data, target=self.targets)
        with self.assertRaisesRegex(GmlError, "两列特征"):
            fit_table(
                features, task="multioutput", algorithm="OrthogonalMatchingPursuit"
            )
        with self.assertRaisesRegex(GmlError, "成分数") as error:
            fit_table(features, task="multioutput", algorithm="PLSRegression")
        self.assertEqual(error.exception.field, "kwargs.n_components")
        model = fit_table(
            features,
            task="multioutput",
            algorithm="PLSRegression",
            kwargs={"n_components": 1},
        )
        self.assertEqual(model.fitted.predict(self.data.head(1)).shape, (1, 2))
