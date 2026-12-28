"""在画布选择对特征或目标有取值要求的算法。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter, saved_params
from check_run import ServiceCase


class ModelRequirementTests(CanvasCase):
    def test_search_and_reuse_a_model_with_a_target_requirement(self):
        page = self.page
        self.click("添加拼图")
        self.click("定义模型")
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        search = dialog.get_by_label("搜索算法", exact=True)
        search.fill("伽马回归")
        expect(dialog.get_by_role("option", name="GammaRegressor")).to_contain_text(
            "大于 0"
        )
        search.fill("泊松回归")
        expect(dialog.get_by_role("option", name="PoissonRegressor")).to_contain_text(
            "至少有一个正数"
        )
        search.press("Enter")
        self.node("define").get_by_title("模型定义", exact=True).drag_to(
            self.node("fit").get_by_title("模型定义", exact=True)
        )
        self.node("fit").click()
        task = page.get_by_label("预测任务", exact=True)
        task.select_option("regression")
        expect(page.locator(".model-source")).to_contain_text("至少有一个正数")
        task.select_option("binary")
        expect(page.locator(".model-requirement")).to_have_count(0)
        expect(page.get_by_role("alert")).to_contain_text("仅适用于回归任务")


class NonnegativeFeatureTests(ServiceCase):
    def test_iris_recover_from_negative_standardized_values(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("预测任务", exact=True).select_option("multiclass")
        choose(page, "cnb")
        expect(page.get_by_label("算法", exact=True)).to_contain_text("补集朴素贝叶斯")
        expect(page.locator(".model-requirement")).to_contain_text("标准化数值")
        enter(page, "α 参数", "0.5")
        self.click("运行至此")
        expect(page.get_by_role("alert")).to_contain_text("非负", timeout=60_000)
        self.node("prep").click()
        standardize = page.get_by_label("标准化数值", exact=True)
        expect(standardize).to_be_checked()
        standardize.uncheck()
        self.node("report").click()
        self.click("运行至此")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible(timeout=60_000)
        params = saved_params(self)
        self.assertEqual(params["algorithm"], "ComplementNB")
        self.assertEqual(params["kwargs"], {"alpha": 0.5})
