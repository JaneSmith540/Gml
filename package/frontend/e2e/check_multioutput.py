"""使用内置表格配置多目标回归，核对同一模型的各个预测和评估出口。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class MultioutputRunTests(ServiceCase):
    def test_multiple_regression_targets_and_single_target_score(self):
        page = self.page
        self.node("source").click()
        page.get_by_label("数据集", exact=True).select_option("load_linnerud")
        self.node("split").click()
        page.get_by_label("目标列", exact=True).select_option("")
        self.node("prep").click()
        self.click("多选")
        targets = page.locator(".column-multi").get_by_label("目标列", exact=True)
        expect(targets).to_be_visible(timeout=60_000)
        targets.click()
        for name in ("target", "Waist", "Pulse"):
            self.click(name)
        self.node("fit").click()
        expect(page.get_by_role("alert")).to_contain_text("多目标回归")
        page.get_by_label("学习场景", exact=True).click()
        self.click("多目标回归")
        self.click("选用多目标回归")
        expect(page.locator(".task-metrics")).to_contain_text("RMSE")
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        expect(dialog.get_by_role("option", name="QuantileRegressor")).to_have_count(0)
        dialog.get_by_label("搜索算法", exact=True).fill("多目标回归 rf")
        dialog.get_by_role("option", name="RandomForestRegressor").click()
        page.get_by_label("运行目标").select_option("fit.predictions")
        self.click("运行至此")
        for prefix in ("实际_", "预测_"):
            expect(self.result.get_by_role("columnheader", name=prefix)).to_have_count(
                3, timeout=60_000
            )
        expect(self.result.get_by_role("columnheader", name="概率_")).to_have_count(0)
        self.node("report").click()
        expect(page.get_by_text("评估全部目标", exact=False)).to_be_visible()
        self.click("运行至此")
        for metric in ("平均 RMSE", "target · R²", "Waist · MAE", "Pulse · RMSE"):
            expect(self.result.get_by_text(metric, exact=True)).to_be_visible()
        page.get_by_label("预测任务", exact=True).select_option("regression")
        page.get_by_label("实际值列", exact=True).select_option("实际_Pulse")
        page.get_by_label("预测值列", exact=True).select_option("预测_Pulse")
        self.click("运行至此")
        expect(self.result.get_by_text("均方根误差 RMSE", exact=True)).to_be_visible()
