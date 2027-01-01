"""用画布配置多个分位数，核对模型参数、预测列和分位数损失。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter, saved_params
from check_run import ServiceCase


class QuantilePanelTests(CanvasCase):
    def test_model_definition_keeps_quantiles_and_warns_on_regular_regression(self):
        page = self.page
        self.click("添加拼图")
        self.click("定义模型")
        choose(page, "QuantileRegressor")
        enter(page, "分位数", "0.1,0.1")
        expect(page.get_by_role("alert")).to_contain_text("重复")
        enter(page, "分位数", "0.1，0.9")
        expect(page.get_by_role("alert")).to_have_count(0)
        field = page.get_by_label("分位数", exact=True)
        self.click("添加分位数")
        expect(field).to_be_focused()
        page.keyboard.type("0.95")
        field.press("Enter")
        expect(field).to_have_value("0.1, 0.9, 0.95")
        self.click("移除最后一个分位数")
        expect(field).to_have_value("0.1, 0.9")
        self.drag_port("define", "fit")
        self.node("fit").click()
        self.choose_task("回归")
        expect(page.get_by_role("alert")).to_contain_text("分位数回归")
        page.get_by_label("回归类型", exact=True).select_option("quantile")
        expect(page.get_by_role("alert")).to_have_count(0)
        expect(page.get_by_label("分位数", exact=True)).to_have_count(0)
        self.node("define").click()
        expect(page.get_by_label("分位数", exact=True)).to_have_value("0.1, 0.9")


class QuantileRunTests(ServiceCase):
    def test_train_multiple_quantiles_and_evaluate_one_or_all(self):
        page = self.page
        self.node("source").click()
        page.get_by_label("数据集", exact=True).select_option("load_diabetes")
        self.node("fit").click()
        self.choose_task("回归", "分位数回归")
        expect(page.locator(".task-metrics")).to_contain_text("分位数损失")
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        expect(
            dialog.get_by_role("option", name="RandomForestRegressor")
        ).to_have_count(0)
        dialog.get_by_role("option", name="QuantileRegressor").click()
        page.locator(".tuning > summary").click()
        expect(page.get_by_label("分位数", exact=True)).to_have_value("0.5")
        enter(page, "分位数", "0.1, 0.5, 0.9")
        enter(page, "α 参数", "0.01")
        page.get_by_label("运行目标").select_option("fit.predictions")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="分位数_")).to_have_count(
            3, timeout=60_000
        )
        self.node("report").click()
        prediction = page.get_by_label("预测值列", exact=True)
        expect(prediction.locator("option:checked")).to_have_text("全部分位数")
        self.click("运行至此")
        expect(self.result.get_by_text("平均分位数损失", exact=True)).to_be_visible()
        expect(self.result.get_by_text("0.9 分位数损失", exact=True)).to_be_visible()
        prediction.select_option("分位数_0.9")
        self.click("运行至此")
        expect(self.result.get_by_text("0.9 分位数损失", exact=True)).to_be_visible()
        expect(self.result.get_by_text("平均分位数损失", exact=True)).to_have_count(0)
        params = saved_params(self)
        self.assertEqual(params["task"], "quantile")
        self.assertEqual(params["kwargs"], {"quantile": [0.1, 0.5, 0.9], "alpha": 0.01})
