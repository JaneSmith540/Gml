"""在画布上选择多列目标，检查算法、预测和逐标签评估。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class MultilabelRunTests(ServiceCase):
    def test_select_targets_and_train(self):
        page = self.page
        self.node("source").click()
        page.get_by_label("数据集", exact=True).select_option(
            "make_multilabel_classification"
        )
        self.node("split").click()
        page.get_by_label("目标列", exact=True).select_option("")
        self.node("prep").click()
        self.click("多选")
        self.click("运行上游，读取列名")
        target = page.locator(".column-multi").get_by_label("目标列", exact=True)
        expect(target).to_be_visible(timeout=60_000)
        target.click()
        for name in ("target", "target_1", "target_2", "target_3", "target_4"):
            self.click(name)
        self.node("fit").click()
        expect(page.get_by_role("alert")).to_contain_text("多标签分类")
        page.get_by_label("学习场景", exact=True).click()
        self.click("多标签分类")
        self.click("选用多标签分类")
        expect(page.locator(".task-metrics")).to_contain_text("汉明损失")
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        expect(dialog.get_by_role("option", name="SVC")).to_have_count(0)
        dialog.get_by_role("option", name="RandomForestClassifier").click()
        page.get_by_label("运行目标").select_option("fit.predictions")
        self.click("运行至此")
        for prefix in ("实际_", "预测_", "概率_"):
            expect(self.result.get_by_role("columnheader", name=prefix)).to_have_count(
                5, timeout=60_000
            )
        self.node("report").click()
        expect(page.get_by_text("评估全部标签", exact=False)).to_be_visible()
        self.click("运行至此")
        for metric in ("整行准确率", "汉明损失", "微平均 F1", "宏平均 F1"):
            expect(self.result.get_by_text(metric, exact=True)).to_be_visible()
        page.get_by_label("预测任务", exact=True).select_option("classification")
        page.get_by_label("实际值列", exact=True).select_option("实际_target")
        page.get_by_label("预测值列", exact=True).select_option("预测_target")
        self.click("运行至此")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible()
