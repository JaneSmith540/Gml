"""从结果面板下载整表，切换切片或预览折时跟随当前视图。"""

import csv

from playwright.sync_api import expect

from check_run import ServiceCase


class DownloadTests(ServiceCase):
    def download(self):
        with self.page.expect_download() as pending:
            self.click("更多预览操作")
            self.click("下载 CSV")
        file = pending.value
        self.assertTrue(file.suggested_filename.endswith(".csv"))
        with file.path().open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_download_from_page_slice_and_fold(self):
        calls = []
        self.page.on(
            "request", lambda request: calls.append(request.url.split("/")[-1])
        )
        self.node("split").click()
        self.page.get_by_label("划分方式", exact=True).select_option("kfold")
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_be_visible(timeout=60_000)
        picker.select_option("source")
        expect(picker).to_have_value("source")
        self.click("下一页")
        expect(self.result).to_contain_text("26–50 / 150 行")
        source = self.download()
        self.assertEqual(len(source), 150)

        picker.select_option("split")
        fold = self.result.get_by_label("预览折")
        fold.select_option("4")
        expect(fold).to_have_value("4")
        self.result.get_by_label("预览表").select_option("second")
        expect(self.result).to_contain_text("1–25 / 30 行")
        valid = self.download()
        self.assertEqual(len(valid), 30)

        picker.select_option("fit.predictions")
        expect(picker).to_have_value("fit.predictions")
        fold.select_option("4")
        expect(self.result).to_contain_text("1–25 / 30 行")
        predictions = self.download()
        self.assertEqual({row["折号"] for row in predictions}, {"4"})
        self.assertEqual(valid, [source[int(row["原行号"]) - 1] for row in predictions])
        self.assertEqual(calls.count("run-all"), 1)
        self.assertNotIn("run", calls)
        self.assertEqual(calls.count("download"), 3)
