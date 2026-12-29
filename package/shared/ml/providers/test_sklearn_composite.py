"""通过公共训练入口验证组合模型的任务、参数、逐折重训和模型复用。"""

from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.nodes.define.execute import define_model
from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.runtime.artifacts import load_model, save_model
from package.shared._error import GmlError
from package.shared.training import train

from .sklearn import estimators


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class CompositeEstimatorTests(unittest.TestCase):
    def test_composite_fields_only_offer_options_for_fresh_models(self):
        tuning = estimators()["TunedThresholdClassifierCV"]
        fields = tuning.execution.fields(tuning)
        self.assertEqual(fields["thresholds"]["min"], 2)
        for key in ("RadiusNeighborsClassifier", "RadiusNeighborsRegressor"):
            spec = estimators()[key]
            self.assertNotIn(
                None, spec.execution.fields(spec)["radius"].get("choices", [])
            )
        self.assertEqual(fields["cv"]["number"], "int")
        self.assertNotIn("prefit", fields["cv"]["choices"])
        self.assertNotIn("refit", fields)
        self.assertIn("DecisionTreeClassifier", fields["base_model"]["choices"])
        self.assertNotIn("decision_function", fields["response_method"]["choices"])

    def test_binary_thresholds_and_multiclass_strategies(self):
        for name, classes in (
            ("FixedThresholdClassifier", 2),
            ("TunedThresholdClassifierCV", 2),
            ("OneVsOneClassifier", 3),
            ("OneVsRestClassifier", 3),
            ("OutputCodeClassifier", 3),
            ("StackingClassifier", 3),
            ("VotingClassifier", 3),
        ):
            with self.subTest(algorithm=name):
                x = [i % classes for i in range(60)]
                rows = pl.DataFrame({"特征": x, "target": ["甲乙丙"[i] for i in x]})
                task = "binary" if classes == 2 else "multiclass"
                if classes == 2:
                    self.assertEqual(estimators()[name].tasks, ("binary",))
                run = train(rows, task=task, algorithm=name, oof_folds=3)
                table = run.predictions
                self.assertEqual(table.height, 60)
                self.assertEqual(evaluate_table(table).folds.height, 3)
                if name not in {
                    "OneVsOneClassifier",
                    "OutputCodeClassifier",
                    "VotingClassifier",
                }:
                    self.assertIn("概率_甲", table.columns)

    def test_explicit_threshold_and_soft_voting_use_class_probabilities(self):
        rows = pl.DataFrame({"特征": range(30), "target": [0, 1] * 15})
        for name, kwargs in (
            ("FixedThresholdClassifier", {"threshold": 0.9}),
            (
                "VotingClassifier",
                {
                    "voting": "soft",
                    "base_model": "RandomForestClassifier",
                    "second_model": "LogisticRegression",
                },
            ),
        ):
            with self.subTest(algorithm=name), TemporaryDirectory() as folder:
                definition = define_model(algorithm=name, seed=16, kwargs=kwargs)
                run = train(rows, definition, task="binary")
                loaded = load_model(save_model(run.fitted, directory=folder))
                output = infer_table(rows, loaded)
                self.assertTrue(output.equals(infer_table(rows, run.fitted)))
                if name == "FixedThresholdClassifier":
                    self.assertEqual(
                        output["预测值"].to_list(),
                        (output["概率_1"] >= 0.9).cast(pl.Int64).to_list(),
                    )
                else:
                    a, b = loaded.model.estimators_
                    self.assertEqual(type(a).__name__, kwargs["base_model"])
                    self.assertEqual(type(b).__name__, kwargs["second_model"])
                    self.assertEqual(a.random_state, 16)

    def test_multilabel_outputs_follow_target_order(self):
        rows = pl.DataFrame(
            {"特征": range(40), "甲": [0, 1] * 20, "乙": [1, 1, 0, 0] * 10}
        )
        for name in ("MultiOutputClassifier", "ClassifierChain", "OneVsRestClassifier"):
            with self.subTest(algorithm=name):
                kwargs = {"base_model": "DecisionTreeClassifier"}
                if name == "ClassifierChain":
                    kwargs["order"] = [1, 0]
                run = train(
                    rows,
                    task="multilabel",
                    target=["乙", "甲"],
                    algorithm=name,
                    kwargs=kwargs,
                    oof_folds=2,
                )
                self.assertEqual(run.predictions.labels, ("乙", "甲"))
                for label in ("乙", "甲"):
                    self.assertTrue(
                        run.predictions[f"概率_{label}"].is_between(0, 1).all()
                    )
                    self.assertEqual(
                        infer_table(rows, run.fitted)[f"概率_{label}"].to_list(),
                        rows[label].to_list(),
                    )
                self.assertEqual(evaluate_table(run.predictions).folds.height, 2)

    def test_missing_label_in_training_reports_column(self):
        rows = pl.DataFrame({"特征": range(12), "甲": [0, 1] * 6, "乙": [0] * 12})
        for name in ("MultiOutputClassifier", "ClassifierChain"):
            with (
                self.subTest(algorithm=name),
                self.assertRaisesRegex(GmlError, "标签「乙」"),
            ):
                train(rows, task="multilabel", target=["甲", "乙"], algorithm=name)

    def test_regressors_refit_and_restore_the_selected_base(self):
        rows = pl.DataFrame({"特征": range(36), "甲": range(10, 46), "乙": range(36)})
        for name, task in (
            ("VotingRegressor", "regression"),
            ("StackingRegressor", "regression"),
            ("RegressorChain", "multioutput"),
            ("MultiOutputRegressor", "multioutput"),
        ):
            with self.subTest(algorithm=name), TemporaryDirectory() as folder:
                target = "甲" if task == "regression" else ["甲", "乙"]
                run = train(rows, task=task, target=target, algorithm=name, oof_folds=3)
                self.assertEqual(evaluate_table(run.predictions).folds.height, 3)
                restored = load_model(save_model(run.fitted, directory=folder))
                self.assertTrue(
                    infer_table(rows, restored).equals(infer_table(rows, run.fitted))
                )

    def test_base_options_reject_other_types_and_unregistered_names(self):
        for key, value in (
            ("base_model", "Ridge"),
            ("base_model", ["DecisionTreeClassifier"]),
            ("second_model", "os.system"),
            ("estimators", []),
        ):
            with (
                self.subTest(key=key, value=value),
                self.assertRaises(GmlError) as caught,
            ):
                define_model(algorithm="VotingClassifier", kwargs={key: value})
            self.assertEqual(caught.exception.field, f"kwargs.{key}")
