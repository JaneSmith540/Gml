"""检查模型参数联动、工作流保存与真实的预测结果。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_run import ServiceCase


def choose(page, algorithm):
    page.get_by_label("算法", exact=True).click()
    search = page.get_by_label("搜索算法", exact=True)
    search.fill(algorithm)
    search.press("Enter")
    group = page.locator(".tuning")
    if group.get_attribute("open") is None:
        group.locator("summary").click()


def enter(page, name, value):
    field = page.get_by_label(name, exact=True)
    field.fill(value)
    field.blur()


def saved_params(case):
    case.click("JSON")
    draft = case.page.get_by_label("工作流 JSON 草稿")
    return json.loads(draft.input_value())["nodes"]["fit"]["params"]


class ModelParameterTests(CanvasCase):
    def test_more_parameters_collapse_below_fields_and_keep_changes(self):
        page = self.page
        self.node("fit").click()
        choose(page, "NuSVC")
        more = page.get_by_role("button", name="更多参数（7）", exact=True)
        cache = page.get_by_label("核缓存大小", exact=True)
        expect(more).to_have_attribute("aria-expanded", "false")
        more.click()
        enter(page, "核缓存大小", "256")
        collapse = page.get_by_role("button", name="收回", exact=True)
        expect(collapse).to_have_attribute("aria-expanded", "true")
        last = page.locator(".model-setting").last.bounding_box()
        self.assertGreaterEqual(collapse.bounding_box()["y"], last["y"] + last["height"])
        collapse.click()
        expect(cache).to_be_hidden()
        more.click()
        expect(cache).to_have_value("256")

    def test_kernel_fields_and_nu_validation(self):
        page = self.page
        self.node("fit").click()
        choose(page, "NuSVC")
        kernel = page.get_by_label("核函数", exact=True)
        gamma = page.get_by_label("核系数", exact=True)
        degree = page.get_by_label("多项式次数", exact=True)
        coef = page.get_by_label("常数项", exact=True)
        expect(kernel).to_have_value("rbf")
        expect(gamma).to_have_value("scale")
        expect(degree).to_be_hidden()
        kernel.select_option("poly")
        expect(degree).to_have_value("3")
        expect(coef).to_be_visible()
        kernel.select_option("linear")
        for field in (degree, gamma, coef):
            expect(field).to_be_hidden()
        enter(page, "ν 参数", "0")
        expect(page.get_by_role("alert")).to_be_visible()
        enter(page, "ν 参数", "0.4")
        expect(page.get_by_role("alert")).to_be_hidden()

    def test_switching_models_drops_previous_options(self):
        page = self.page
        self.node("fit").click()
        choose(page, "NuSVC")
        page.get_by_label("核函数", exact=True).select_option("sigmoid")
        choose(page, "RandomForestClassifier")
        expect(page.get_by_label("核函数", exact=True)).to_be_hidden()
        enter(page, "估计器数量", "12")
        page.locator(".extra > summary").click()
        enter(page, "树的最大深度", "4")
        params = saved_params(self)
        self.assertEqual(params["kwargs"], {"n_estimators": 12})
        self.assertEqual(params["max_depth"], 4)

    def test_json_sync_and_reset_preserve_unrelated_options(self):
        page = self.page
        self.node("fit").click()
        choose(page, "NuSVC")
        page.locator(".extra > summary").click()
        page.get_by_text("编辑模型参数 JSON").click()
        raw = page.get_by_label("额外模型参数", exact=True)
        raw.fill('{"kernel":"poly","degree":2,"nu":0.3,"random_state":10}')
        raw.blur()
        expect(page.get_by_label("多项式次数", exact=True)).to_have_value("2")
        self.click("重置ν 参数")
        page.get_by_label("核函数", exact=True).select_option("linear")
        self.assertEqual(
            json.loads(raw.input_value()), {"kernel": "linear", "random_state": 10}
        )
        self.click("恢复默认值")
        expect(raw).to_have_value("{}")
        expect(page.get_by_label("核函数", exact=True)).to_have_value("rbf")

    def test_forest_distinguishes_all_features_from_one(self):
        page = self.page
        self.node("fit").click()
        choose(page, "RandomForestRegressor")
        selector = page.get_by_label("最大特征数", exact=True)
        expect(selector).to_have_value("all")
        selector.select_option("custom")
        enter(page, "自定义最大特征数", "1")
        self.assertEqual(saved_params(self)["kwargs"], {"max_features": 1})


class ModelParameterRunTests(ServiceCase):
    def test_poly_kernel_and_probability_predictions(self):
        page = self.page
        self.node("fit").click()
        choose(page, "NuSVC")
        page.get_by_label("核函数", exact=True).select_option("poly")
        enter(page, "多项式次数", "2")
        page.get_by_label("核系数", exact=True).select_option("custom")
        enter(page, "自定义核系数", "0.25")
        enter(page, "ν 参数", "0.4")
        page.get_by_label("概率预测", exact=True).check()
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_be_visible(timeout=60_000)
        picker.select_option("fit.predictions")
        expect(self.result.get_by_role("columnheader", name="概率_")).to_have_count(3)
        self.assertEqual(
            saved_params(self)["kwargs"],
            {
                "kernel": "poly",
                "degree": 2,
                "gamma": 0.25,
                "nu": 0.4,
                "probability": True,
            },
        )
