"""从 Python 工作流到内核运行、工件恢复和提交文件的验收测试。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

from package.runtime import steps as ml
from package.runtime.artifacts import (
    load_data,
    load_model,
    load_preprocessor,
    load_report,
)
from package.runtime.kernel import LocalKernel
from package.runtime.python_view import parse_python
from package.shared._error import GmlError


@unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
class AcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "输出"
        self.output.mkdir()
        self.kernel = self.enterContext(
            LocalKernel(directory=self.root, output_directory=self.output)
        )

    def save(self, run, target, kind, **options):
        request = {**run, "target": target, "kind": kind, **options}
        return self.kernel.request("save", request)["folder"]

    def test_sklearn_restored_model_reproduces_selected_fold(self):
        graph = parse_python(
            """from package.runtime import steps as ml
raw = ml.sklearn_dataset(dataset="load_diabetes")
split = ml.split_table(raw, method="kfold", target="target", task="regression", folds=4, fold=3)
prep = ml.prepare_table(split.first, split.second)
fit = ml.fit_table(prep)
report = ml.evaluate_table(fit.predictions)
"""
        )
        result = self.kernel.request(
            "run-all", {"workspace": "sklearn", "graph": graph}
        )
        run = {"workspace": "sklearn", "runId": result["runId"]}
        model_path = self.save(run, "fit", "model")
        rules_path = self.save(run, "prep", "preprocessor")
        valid_path = self.save(run, "split", "data", table="second")
        oof_path = self.save(run, "fit.predictions", "data", table="table")
        report_path = self.save(run, "report", "report")
        self.kernel.close()

        # 折外预测覆盖每个样本一次，整体误差可由落盘后的预测表独立计算。
        oof = load_data(oof_path)
        report = load_report(report_path)
        self.assertEqual(oof["原行号"].to_list(), list(range(1, 443)))
        self.assertEqual(report.folds["折号"].to_list(), [1, 2, 3, 4])
        for number, count in report.folds.select("折号", "行数").iter_rows():
            self.assertEqual(oof.filter(pl.col("折号") == number).height, count)
        error = (oof["实际值"] - oof["预测值"]).abs().mean()
        self.assertAlmostEqual(report.metrics["mae"], error)

        # 模型与预处理器只对应当前折。用恢复的验证切片核对行号、目标值和预测。
        model = load_model(model_path)
        rules = load_preprocessor(rules_path)
        valid = load_data(valid_path)
        features = valid.drop("target")
        self.assertEqual(rules.train_rows, oof.height - valid.height)
        assert_frame_equal(
            rules.transform(features), model.preprocessor.transform(features)
        )
        selected = oof.filter(pl.col("折号") == 3)
        self.assertEqual(valid.row_ids.to_list(), selected["原行号"].to_list())
        self.assertEqual(valid["target"].to_list(), selected["实际值"].to_list())
        assert_series_equal(
            pl.Series("预测值", model.predict(features)), selected["预测值"]
        )

    def test_local_csv_recover_after_template_error_and_match_saved_predictions(self):
        (self.root / "训练.csv").write_text(
            "数量,类别\n" + "".join(f"{i},{int(i >= 6)}\n" for i in range(12)),
            encoding="utf-8",
        )
        (self.root / "待预测.csv").write_text(
            "编号,数量\n007,11\n002,0\n", encoding="utf-8"
        )
        template = self.root / "模板.csv"
        template.write_text("id,score\n002,\n7,\n", encoding="utf-8")
        graph = parse_python(
            """from package.runtime import steps as ml
train = ml.read_table(file="训练.csv")
split = ml.split_table(train, method="kfold", target="类别", folds=3, fold=2)
prep = ml.prepare_table(split.first, split.second)
fit = ml.fit_table(prep, task="classification")
report = ml.evaluate_table(fit.predictions)
extra = ml.read_table(file="待预测.csv", text_columns="编号")
pred = ml.infer_table(data=extra, model=fit.fitted, id_column="编号")
columns = ml.select_columns(pred, columns={"pairs": [["概率_1", "score"], ["编号", "id"]]})
sample = ml.read_table(file="模板.csv", text_columns="id")
submit = ml.export_table(columns, sample, filename="提交.csv", id_column="id", probability_columns="score")
"""
        )
        request = {"workspace": "local", "graph": graph}
        with self.assertRaises(GmlError) as caught:
            self.kernel.request("run-all", request)
        error = caught.exception
        self.assertEqual(error.code, "SUBMISSION_ID_MISMATCH")
        self.assertEqual((error.node_id, error.port), ("submit", "template"))
        self.assertEqual(error.details, {"column": "id", "row": 2})
        self.assertFalse(list(self.output.iterdir()))

        # 只改模板后在同一个内核重试，提交顺序由模板指定。
        template.write_text("id,score\n002,\n007,\n", encoding="utf-8")
        result = self.kernel.request("run-all", request)
        run = {"workspace": "local", "runId": result["runId"]}
        pred_path = self.save(run, "pred", "data", table="table")
        model_path = self.save(run, "fit", "model")
        self.kernel.close()

        pred = load_data(pred_path)
        self.assertEqual(pred["编号"].to_list(), ["007", "002"])
        new = pl.DataFrame({"编号": ["007", "002"], "数量": [11, 0]})
        restored = ml.infer_table(new, load_model(model_path), id_column="编号")
        assert_frame_equal(pred, restored)
        submitted = pl.read_csv(
            self.output / "提交.csv", schema_overrides={"id": pl.String}
        )
        self.assertEqual(submitted.columns, ["id", "score"])
        self.assertEqual(submitted["id"].to_list(), ["002", "007"])
        self.assertLess(submitted["score"][0], submitted["score"][1])
        assert_series_equal(submitted["score"], pred["概率_1"].reverse().alias("score"))
