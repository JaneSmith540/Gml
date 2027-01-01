"""切换折和翻页只请求预览，划分参数与训练结果保持不变。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class FoldTests(ServiceCase):
    def test_split_fold_and_page(self):
        runs = []
        self.page.on(
            "request",
            lambda r: runs.append(r.url) if r.url.endswith("/api/run") else None,
        )
        self.node("split").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("120 行", timeout=60_000)
        selector = self.result.get_by_label("预览折")
        expect(selector).to_have_count(0)
        self.page.get_by_label("划分方式", exact=True).select_option("kfold")
        self.click("运行至此")
        expect(selector).to_have_value("1")
        self.click("下一页")
        expect(self.result).to_contain_text("26–50 / 120 行")
        selector.select_option("3")
        expect(self.result).to_contain_text("第 3/5 折")
        expect(self.result).to_contain_text("1–25 / 120 行")
        self.result.get_by_label("预览表").select_option("second")
        self.click("下一页")
        expect(self.result).to_contain_text("26–30 / 30 行")
        expect(selector).to_have_value("3")
        expect(self.page.get_by_label("当前折", exact=True)).to_have_value("1")
        self.assertEqual(len(runs), 2)

    def test_filter_predictions_and_scores(self):
        self.node("split").click()
        self.page.get_by_label("划分方式", exact=True).select_option("kfold")
        self.node("fit").click()
        self.page.get_by_label("运行目标").select_option("fit.predictions")
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 150 行", timeout=60_000)
        selector = self.result.get_by_label("预览折")
        selector.select_option("4")
        expect(self.result).to_contain_text("1–25 / 30 行")
        self.click("下一页")
        expect(self.result).to_contain_text("26–30 / 30 行")
        expect(selector).to_have_value("4")
        selector.select_option("")
        expect(self.result).to_contain_text("1–25 / 150 行")
        self.node("report").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("各折得分")
        expect(self.result).to_contain_text("1–5 / 5 行")
        selector.select_option("2")
        expect(self.result).to_contain_text("1–1 / 1 行")
        expect(self.result.locator("tbody td").first).to_have_text("2")
        expect(self.result).to_contain_text("整体准确率")
