"""评估保存当前报告的完整指标，表格保存所选折。"""

from zipfile import ZipFile

from playwright.sync_api import expect

from check_run import ServiceCase
from package.runtime.artifacts import load_data, load_report


class SaveReportTests(ServiceCase):
    def save(self, button):
        if self.result.get_by_label("预览折").count():
            self.click("更多预览操作")
        with self.page.expect_download() as pending:
            self.click(button)
        folder = self.root / button
        folder.mkdir()
        with ZipFile(pending.value.path()) as archive:
            for name in archive.namelist():
                self.assertIn(
                    name,
                    {
                        "metrics.json",
                        "metadata.json",
                        "fold_scores.parquet",
                        "data.parquet",
                    },
                )
                (folder / name).write_bytes(archive.read(name))
        return folder

    def test_save_all_scores_and_selected_row(self):
        self.node("split").click()
        self.page.get_by_label("划分方式", exact=True).select_option("kfold")
        self.node("report").click()
        self.click("运行至此")
        selector = self.result.get_by_label("预览折")
        expect(selector).to_be_visible(timeout=60_000)
        selector.select_option("3")
        expect(self.result).to_contain_text("1–1 / 1 行")
        report = load_report(self.save("保存评估结果"))
        self.assertEqual(report.folds.height, 5)
        self.assertIn("accuracy", report.metrics)
        selected = load_data(self.save("保存数据"))
        self.assertEqual(selected["折号"].to_list(), [3])
        self.assertEqual(selected["准确率"][0], report.folds["accuracy"][2])
        expect(selector).to_have_value("3")

    def test_save_without_folds(self):
        self.node("report").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("准确率", timeout=60_000)
        report = load_report(self.save("保存评估结果"))
        self.assertTrue(report.folds.is_empty())
        self.assertIn("accuracy", report.metrics)
        expect(self.result.get_by_role("button", name="保存数据")).to_have_count(0)
