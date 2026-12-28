"""在一块拼图里选择模型并设置参数，核对训练结果、连线和组合公开项。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter
from check_run import ServiceCase
from package.runtime.artifacts import load_model


def add_forest(case):
    case.click("添加拼图")
    expect(case.page.get_by_role("button", name="配置模型", exact=True)).to_have_count(
        0
    )
    case.click("定义模型")
    choose(case.page, "RandomForestClassifier")
    name = case.node("define").locator(".piece-head strong")
    expect(name).to_have_text("随机森林分类")
    case.assertTrue(name.evaluate("e => e.scrollWidth <= e.clientWidth"))
    enter(case.page, "树的最大深度", "3")
    enter(case.page, "随机种子", "17")
    enter(case.page, "估计器数量", "9")
    case.node("define").get_by_title("模型定义", exact=True).drag_to(
        case.node("fit").get_by_title("模型定义", exact=True)
    )
    case.node("fit").click()


class ModelPieceTests(ServiceCase):
    use_output = True

    def test_upstream_settings_override_local_model_until_disconnected(self):
        page = self.page
        self.node("fit").click()
        choose(page, "KNeighborsClassifier")
        enter(page, "近邻数量", "7")

        add_forest(self)
        algorithm = page.get_by_label("算法", exact=True)
        expect(algorithm).to_be_hidden()
        expect(page.get_by_label("近邻数量", exact=True)).to_have_count(0)
        expect(page.get_by_label("随机种子", exact=True)).to_have_count(0)
        page.locator(".incoming > summary").click()
        connection = page.get_by_label("模型定义（可选）", exact=True)
        expect(connection).to_have_value("define.output")
        expect(connection.locator('option[value="prep.prepared"]')).to_have_count(0)
        expect(connection.locator('option[value="prep.rules"]')).to_have_count(0)
        self.click("运行至此")
        expect(self.result).to_contain_text("RandomForestClassifier", timeout=60_000)

        # 从本次测试的临时目录加载模型，确认参数确实用于拟合。
        self.click("保存模型")
        expect(self.result.get_by_role("status")).to_contain_text("model.joblib")
        folder = next(self.root.glob("*/model.joblib")).parent
        forest = load_model(folder).model
        self.assertEqual(len(forest.estimators_), 9)
        self.assertEqual(forest.max_depth, 3)
        self.assertEqual(forest.random_state, 17)

        connection.select_option("")
        expect(algorithm).to_contain_text("K 近邻分类")
        expect(page.get_by_label("近邻数量", exact=True)).to_have_value("7")
        self.click("运行至此")
        expect(self.result).to_contain_text("KNeighborsClassifier", timeout=60_000)


class ModelConnectionTests(CanvasCase):
    def test_switch_algorithm_at_source_clears_previous_model_options(self):
        page = self.page
        add_forest(self)
        self.click("前往「随机森林分类」")
        expect(page.get_by_label("树的最大深度", exact=True)).to_have_value("3")
        enter(page, "拼图名称", "花种分类器")
        choose(page, "KNeighborsClassifier")
        expect(self.node("define")).to_contain_text("花种分类器")
        expect(page.get_by_label("树的最大深度", exact=True)).to_have_count(0)
        expect(page.get_by_label("估计器数量", exact=True)).to_have_count(0)
        enter(page, "近邻数量", "11")
        self.click("JSON")
        nodes = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())["nodes"]
        self.assertEqual(nodes["define"]["params"]["algorithm"], "KNeighborsClassifier")
        self.assertEqual(nodes["define"]["params"]["kwargs"], {"n_neighbors": 11})
        self.assertEqual(nodes["fit"]["inputs"]["definition"], "define")

    def test_group_exposes_depth_from_model_definition(self):
        page = self.page
        add_forest(self)
        self.node("define").click()
        page.get_by_text("编辑模型参数 JSON").click()
        enter(page, "额外模型参数", '{"n_estimators":9,"max_depth":null}')
        depth = page.get_by_label("树的最大深度", exact=True)
        expect(depth).to_have_attribute("placeholder", "不限")
        enter(page, "额外模型参数", '{"n_estimators":9,"max_depth":2}')
        expect(depth).to_have_value("2")
        self.node("fit").click(modifiers=["Control"])
        self.click("封装为组合拼图")
        self.click("设置公开项")
        self.click("参数")
        dialog = page.get_by_role("dialog", name="设置公开项")
        expect(dialog.get_by_label("公开 训练模型 · 算法", exact=True)).to_have_count(0)
        dialog.get_by_label("公开 随机森林分类 · 树的最大深度").check()
        dialog.get_by_label("随机森林分类 · 树的最大深度 的对外名称").fill("树深上限")
        self.click("应用")
        expect(page.get_by_label("树深上限", exact=True)).to_have_value("2")
        enter(page, "树深上限", "8")
        self.node("group").dblclick()
        self.node("define").click()
        expect(depth).to_have_value("8")
        self.click("JSON")
        nodes = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())["nodes"]
        params = nodes["define"]["params"]
        self.assertEqual(params["max_depth"], 8)
        self.assertEqual(params["kwargs"], {"n_estimators": 9})
