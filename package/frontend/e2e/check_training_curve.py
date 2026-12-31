"""查看训练损失只读取当前模型的历史记录，切换轮次不会重新训练。"""

from playwright.sync_api import expect

from check_model_parameters import choose, enter
from check_run import ServiceCase


class TrainingCurveTests(ServiceCase):
    def train(self, algorithm):
        self.node("fit").click()
        choose(self.page, algorithm)
        self.click("运行至此")
        expect(self.result).to_contain_text("模型概览", timeout=60_000)
        self.click("训练过程")

    def test_mlp_history_and_saved_model(self):
        calls = []
        self.page.on("request", lambda req: calls.append(req.url.split("/")[-1]))
        self.train("MLPClassifier")
        chart = self.result.get_by_role("img", name="训练损失")
        expect(chart).to_be_visible()
        expect(self.result).to_contain_text("Epoch")
        chart.focus()
        chart.press("Home")
        expect(self.result).to_contain_text("第 1 轮")
        chart.press("ArrowRight")
        expect(self.result).to_contain_text("第 2 轮")
        chart.press("ArrowLeft")
        expect(self.result).to_contain_text("第 1 轮")

        self.click("关闭结果")
        self.click("对象栏")
        self.click("模型对象")
        self.click("多层感知机分类 · v1")
        expect(self.result).to_contain_text("模型概览")
        self.click("关闭对象栏")
        self.click("训练过程")
        expect(chart).to_be_visible()
        self.assertEqual(calls.count("object-preview"), 1)
        self.assertEqual(calls.count("run"), 1)
        self.assertNotIn("run-all", calls)

    def test_boosting_uses_iterations(self):
        self.train("GradientBoostingClassifier")
        expect(self.result.get_by_role("img", name="训练损失")).to_be_visible()
        expect(self.result).to_contain_text("迭代轮次")
        expect(self.result).not_to_contain_text("Epoch")

    def test_model_without_history(self):
        self.train("LogisticRegression")
        expect(self.result).to_contain_text("没有记录逐轮损失")
        expect(self.result.get_by_role("img", name="训练损失")).to_have_count(0)

    def test_one_epoch_has_a_point_without_an_invented_line(self):
        self.node("fit").click()
        choose(self.page, "MLPClassifier")
        self.page.get_by_role("button", name="更多参数").click()
        enter(self.page, "最大迭代次数", "1")
        self.click("运行至此")
        expect(self.result).to_contain_text("模型概览", timeout=60_000)
        self.click("训练过程")
        chart = self.result.get_by_role("img", name="训练损失")
        expect(self.result).to_contain_text("第 1 轮 / 共 1 轮")
        expect(chart.locator("circle")).to_have_count(1)
        expect(chart.locator("polyline, polygon")).to_have_count(0)
