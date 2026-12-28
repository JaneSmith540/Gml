"""在鸢尾花工作流中连接模型拼图，核对实际训练参数和断开后的本地设置。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter
from check_run import ServiceCase
from package.runtime.artifacts import load_model


def select_algorithm(page, name):
    page.get_by_label("算法", exact=True).click()
    search = page.get_by_label("搜索算法", exact=True)
    search.fill(name)
    search.press("Enter")


def add_forest(case):
    case.click("添加拼图")
    case.click("选择模型")
    select_algorithm(case.page, "RandomForestClassifier")
    case.click("添加拼图")
    case.click("配置模型")
    source = case.page.get_by_label("模型定义", exact=True)
    expect(source).to_have_value("define.output")
    # 训练好的模型和预处理器都不能作为待配置的模型定义。
    expect(source.locator('option[value="fit.fitted"]')).to_have_count(0)
    expect(source.locator('option[value="prep.rules"]')).to_have_count(0)
    case.page.locator(".tuning > summary").click()
    enter(case.page, "估计器数量", "9")


class ModelPieceTests(ServiceCase):
    use_output = True

    def test_upstream_settings_override_local_model_until_disconnected(self):
        page = self.page
        fit = self.node("fit")
        fit.click()
        choose(page, "KNeighborsClassifier")
        enter(page, "近邻数量", "7")

        add_forest(self)
        page.locator(".extra > summary").click()
        enter(page, "树的最大深度", "3")
        enter(page, "随机种子", "17")

        self.node("configure").get_by_title("已配置的模型定义", exact=True).drag_to(
            fit.get_by_title("模型定义", exact=True)
        )
        fit.click()
        algorithm = page.get_by_label("算法", exact=True)
        expect(algorithm).to_be_hidden()
        expect(page.get_by_label("近邻数量", exact=True)).to_have_count(0)
        expect(page.get_by_label("随机种子", exact=True)).to_have_count(0)
        page.locator(".incoming > summary").click()
        connection = page.get_by_label("模型定义（可选）", exact=True)
        expect(connection).to_have_value("configure.output")
        expect(connection.locator('option[value="define.output"]')).to_have_count(1)
        expect(connection.locator('option[value="prep.prepared"]')).to_have_count(0)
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
    def test_direct_definition_and_incompatible_downstream_options(self):
        page = self.page
        add_forest(self)
        self.click("前往「选择模型」")
        select_algorithm(page, "KNeighborsClassifier")
        expect(page.get_by_role("alert")).to_contain_text("n_estimators")
        self.click("前往「配置模型」")
        self.click("清除不支持的参数")
        expect(page.get_by_role("alert")).to_have_count(0)

        fit = self.node("fit")
        self.node("define").get_by_title("模型定义", exact=True).drag_to(
            fit.get_by_title("模型定义", exact=True)
        )
        fit.click()
        expect(page.get_by_label("算法", exact=True)).to_be_hidden()
        self.click("前往「选择模型」")
        expect(page.get_by_label("算法", exact=True)).to_contain_text("K 近邻分类")
