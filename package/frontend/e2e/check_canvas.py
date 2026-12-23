"""用独立浏览器验证画布，所有页面请求都从本机构建目录读取。"""

from pathlib import Path
import unittest
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

DIST = Path(__file__).resolve().parents[1] / "dist"


def static_asset(route):
    """只返回构建目录内的文件，拦截其他请求。"""
    url = urlsplit(route.request.url)
    if url.scheme != "https" or url.netloc != "gml.test":
        return route.abort()
    path = (DIST / (url.path.lstrip("/") or "index.html")).resolve()
    if not path.is_relative_to(DIST) or not path.is_file():
        return route.abort()
    route.fulfill(path=path)


class CanvasCase(unittest.TestCase):
    def setUp(self):
        self.assertTrue((DIST / "index.html").is_file(), "请先构建前端。")
        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        browser = playwright.chromium.launch(headless=True)
        self.addCleanup(browser.close)
        self.page = browser.new_page(service_workers="block")
        self.page.set_default_timeout(6000)
        self.page.route("**/*", static_asset)
        self.page.goto("https://gml.test/")

    def click(self, label):
        self.page.get_by_role("button", name=label, exact=True).click()

    def node(self, key):
        return self.page.locator(f'.react-flow__node[data-id="{key}"]')


class CanvasTests(CanvasCase):
    def test_algorithm_search_and_task_change(self):
        page = self.page
        self.node("fit").click()
        task = page.get_by_label("预测任务", exact=True)
        algorithm = page.get_by_label("算法", exact=True)
        depth = page.get_by_label("树的最大深度")
        task.select_option("classification")
        algorithm.fill("RF")
        expect(page.get_by_role("option", name="RandomForestRegressor")).to_have_count(0)
        page.get_by_role("option", name="RandomForestClassifier").click()
        expect(depth).to_be_visible()
        task.select_option("regression")
        expect(algorithm).to_have_value("随机森林分类")
        expect(page.get_by_text("当前算法仅适用于分类任务", exact=False)).to_be_visible()
        algorithm.fill("岭回归")
        expect(page.get_by_role("group", name="线性模型")).to_be_visible()
        algorithm.fill("LinearRegression")
        algorithm.press("Enter")
        expect(algorithm).to_have_value("线性回归")
        expect(depth).to_have_count(0)
        algorithm.click()
        expect(page.get_by_role("group", name="最近使用")).to_contain_text("LinearRegression")
        algorithm.press("ArrowDown")
        algorithm.press("Escape")
        expect(algorithm).to_have_value("线性回归")

    def test_move_and_connect_then_refresh(self):
        page = self.page
        expect(self.node("prep")).to_be_in_viewport()
        head = self.node("source").locator(".piece-head")
        rect = head.bounding_box()
        x, y = rect["x"] + 25, rect["y"] + 20
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 40, y - 50, steps=12)
        page.mouse.up()
        expect(head).to_be_visible()
        self.assertLess(head.bounding_box()["y"], rect["y"] - 20)
        self.node("split").locator(".source").first.drag_to(
            self.node("profile").locator(".target")
        )
        self.node("profile").click()
        entry = page.get_by_label("数据表", exact=True)
        expect(entry).to_have_value("split.first")
        page.reload()
        self.node("profile").click()
        expect(entry).to_have_value("split.first")

    def test_history_and_start_points(self):
        page = self.page
        self.node("split").click()
        page.get_by_label("划分方式").select_option("kfold")
        folds = page.get_by_label("折数", exact=True)
        folds.fill("3")
        folds.blur()
        self.node("prep").click(modifiers=["Control"])
        page.keyboard.press("Delete")
        expect(self.node("prep")).to_have_count(0)
        expect(self.node("split")).to_have_count(0)
        page.keyboard.press("Control+z")
        expect(self.node("prep")).to_have_count(1)
        start = page.get_by_label("工作流起点")
        start.select_option("local")
        expect(page.get_by_label("数据文件", exact=True)).to_be_visible()
        start.select_option("sklearn")
        self.node("split").click()
        expect(folds).to_have_value("3")

    def test_add_multiple_inputs(self):
        self.click("添加拼图")
        self.page.get_by_placeholder("搜索拼图或功能").fill("合并列")
        self.page.get_by_role("button", name="合并列").first.click()
        slots = self.node("merge").locator(".target")
        expect(slots).to_have_count(2)
        self.click("添加输入")
        expect(slots).to_have_count(3)
        self.page.get_by_label("数据表 1").select_option("fit.predictions")
        self.page.get_by_label("数据表 2").select_option("split.second")
        self.click("撤销")
        expect(self.page.get_by_label("数据表 2")).to_have_value("")
        expect(self.page.get_by_label("数据表 1")).to_have_value("fit.predictions")


if __name__ == "__main__":
    unittest.main()
