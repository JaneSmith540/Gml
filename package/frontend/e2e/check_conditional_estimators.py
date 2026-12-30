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
        self.choose_task("回归")
        expect(page.locator(".model-source")).to_contain_text("至少有一个正数")
        self.choose_task("分类", "二分类")
        expect(page.locator(".model-requirement")).to_have_count(0)
        expect(page.get_by_role("alert")).to_contain_text("仅适用于回归任务")


class CompositeModelTests(CanvasCase):
    def test_automatic_training_suggests_the_required_task(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        for name, task in (
            ("ClassifierChain", "多标签分类"),
            ("MultiOutputRegressor", "多目标回归"),
        ):
            dialog.get_by_label("搜索算法").fill(name)
            expect(dialog.get_by_role("status")).to_contain_text(task)
            expect(dialog.get_by_role("option", name=name)).to_have_count(0)
        page.keyboard.press("Escape")
        self.choose_task("回归", "多目标回归")
        choose(page, "MultiOutputRegressor")
        expect(page.get_by_label("基础模型", exact=True)).to_have_value("Ridge")

    def test_base_models_are_visible_and_stored_by_class_name(self):
        page = self.page
        self.node("fit").click()
        self.choose_task("分类", "二分类")
        choose(page, "VotingClassifier")
        first = page.get_by_label("基础模型", exact=True)
        second = page.get_by_label("第二个基础模型", exact=True)
        expect(first).to_have_value("LogisticRegression")
        expect(second).to_have_value("DecisionTreeClassifier")
        first.select_option(label="随机森林分类")
        second.select_option(label="逻辑回归")
        self.assertEqual(
            saved_params(self)["kwargs"],
            {
                "base_model": "RandomForestClassifier",
                "second_model": "LogisticRegression",
            },
        )

    def test_self_training_shows_the_active_selection_rule(self):
        page = self.page
        self.node("fit").click()
        choose(page, "SelfTrainingClassifier")
        expect(page.get_by_label("基础模型", exact=True)).to_be_visible()
        expect(page.locator(".model-requirement")).to_contain_text("-1")
        threshold = page.get_by_label("判定阈值", exact=True)
        expect(threshold).to_be_visible()
        enter(page, "判定阈值", "1")
        expect(page.get_by_role("alert")).to_contain_text("小于 1")
        enter(page, "判定阈值", "0.6")
        page.get_by_label("评判准则", exact=True).select_option("k_best")
        expect(threshold).to_have_count(0)
        expect(page.get_by_label("每轮新增样本数", exact=True)).to_be_visible()
        self.assertEqual(saved_params(self)["kwargs"], {"criterion": "k_best"})


class NonnegativeFeatureTests(ServiceCase):
    def test_iris_recover_from_negative_standardized_values(self):
        page = self.page
        self.node("fit").click()
        self.choose_task("分类", "多分类")
        choose(page, "cnb")
        expect(page.get_by_label("算法", exact=True)).to_contain_text("补集朴素贝叶斯")
        expect(page.locator(".model-requirement")).to_contain_text("「标准化方法」设为「无」")
        enter(page, "α 参数", "0.5")
        self.click("运行至此")
        expect(page.get_by_role("alert")).to_contain_text("非负", timeout=60_000)
        self.node("prep").click()
        scaling = page.get_by_role("combobox", name="标准化方法", exact=True)
        expect(scaling).to_have_value("zscore")
        scaling.select_option(label="无")
        self.node("report").click()
        self.click("运行至此")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible(timeout=60_000)
        params = saved_params(self)
        self.assertEqual(params["algorithm"], "ComplementNB")
        self.assertEqual(params["kwargs"], {"alpha": 0.5})
