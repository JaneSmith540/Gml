"""用独立浏览器验证画布，所有页面请求都从本机构建目录读取。"""

from pathlib import Path
import re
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

    def clear_canvas(self):
        self.node("source").click()
        self.page.keyboard.press("Control+a")
        self.page.keyboard.press("Delete")
        expect(self.page.get_by_role("button", name="添加第一块拼图")).to_be_visible()

    def start_local_table(self):
        self.clear_canvas()
        self.click("添加第一块拼图")
        self.click("读取本地表格")
        expect(self.node("file")).to_be_visible()

    def choose_task(self, label, subtype=None):
        self.page.get_by_label("预测任务", exact=True).click()
        if label == "自动判断":
            self.click(label)
            return
        self.click(label)
        if subtype:
            self.click(subtype)
        self.click("选用" + label)

    def node(self, key):
        return self.page.locator(f'.react-flow__node[data-id="{key}"]')

    def drag_port(self, source, target, *, center=False):
        target_area = ".piece-head" if center else ".target"
        self.node(source).locator(".source").drag_to(self.node(target).locator(target_area))

    def click_wire(self, path, button="left"):
        # 水平线的包围框高度为零，沿 SVG 路径定位可点击的中点。
        point = path.evaluate("""path => {
          const mid = path.getPointAtLength(path.getTotalLength() / 2)
          const point = mid.matrixTransform(path.getScreenCTM())
          return { x: point.x, y: point.y }
        }""")
        self.page.mouse.click(point["x"], point["y"], button=button)


class CanvasTests(CanvasCase):
    def test_reopen_iris_draft_removes_profile_and_keeps_edits(self):
        self.page.evaluate("""() => {
            const key = 'gml.canvas.sklearn'
            const graph = JSON.parse(localStorage.getItem(key))
            graph.nodes.source.name = '我的鸢尾花'
            graph.nodes.profile = {type: 'table.Profile@1', inputs: {data: 'source'}}
            graph.layout.profile = {x: 180, y: 120}
            localStorage.setItem(key, JSON.stringify(graph))
        }""")
        self.page.reload()
        expect(self.node("source")).to_contain_text("我的鸢尾花")
        expect(self.node("profile")).to_have_count(0)
        expect(self.page.locator(".react-flow__edge")).to_have_count(4)
        saved = self.page.evaluate("JSON.parse(localStorage.getItem('gml.canvas.sklearn'))")
        self.assertNotIn("profile", saved["nodes"])
        self.assertNotIn("profile", saved["layout"])

    def test_add_evaluation_after_training(self):
        self.node("report").click()
        self.page.keyboard.press("Delete")
        self.node("fit").click()
        self.click("添加拼图")
        self.page.get_by_role("button", name="评估模型").click()
        added = self.node("evaluate")
        expect(added).to_be_visible()
        expect(self.page.get_by_label("含实际值和预测值的表格", exact=True)).to_have_value(
            "fit.predictions"
        )
        fit = self.node("fit").bounding_box()
        self.assertGreater(added.bounding_box()["x"], fit["x"] + fit["width"])
        self.assertAlmostEqual(added.bounding_box()["y"], fit["y"], delta=1)
        self.click("撤销")
        expect(added).to_have_count(0)
        self.click("重做")
        expect(self.page.locator(".react-flow__edge")).to_have_count(4)

    def test_algorithm_search_and_task_change(self):
        page = self.page
        self.node("fit").click()
        algorithm = page.get_by_label("算法", exact=True)
        dialog = page.get_by_role("dialog", name="选择算法")
        search = dialog.get_by_label("搜索算法", exact=True)
        forest = dialog.get_by_role("option", name="RandomForestClassifier")
        depth = page.get_by_label("树的最大深度")
        self.choose_task("分类")
        algorithm.click()
        expect(search).to_be_focused()
        self.click("集成学习")
        expect(forest).to_be_visible()
        expect(dialog.get_by_role("option", name="RandomForestRegressor")).to_have_count(0)
        self.click("线性模型")
        expect(forest).to_have_count(0)
        search.fill("random forest")
        expect(forest).to_be_visible()
        search.fill("rf")
        forest.click()
        expect(dialog).to_be_hidden()
        page.locator(".extra > summary").click()
        expect(depth).to_be_visible()
        self.choose_task("回归")
        expect(algorithm).to_contain_text("随机森林分类")
        expect(page.get_by_text("当前算法仅适用于分类任务", exact=False)).to_be_visible()
        algorithm.click()
        search.fill("岭回归")
        expect(dialog.get_by_role("option", name="BayesianRidge")).to_be_visible()
        search.fill("LinearRegression")
        search.press("Enter")
        expect(dialog).to_be_hidden()
        expect(algorithm).to_contain_text("线性回归")
        expect(depth).to_have_count(0)
        algorithm.click()
        expect(dialog.get_by_text("最近使用", exact=True)).to_be_visible()
        search.press("ArrowDown")
        search.press("Escape")
        expect(dialog).to_be_hidden()
        expect(algorithm).to_contain_text("线性回归")

    def test_dismiss_algorithm_picker_without_changing_selection(self):
        page = self.page
        self.node("fit").click()
        algorithm = page.get_by_label("算法", exact=True)
        dialog = page.get_by_role("dialog", name="选择算法")
        close = dialog.get_by_role("button", name="关闭算法选择")
        for target in (algorithm, close, page.get_by_text("GML", exact=True)):
            algorithm.click()
            dialog.get_by_label("搜索算法", exact=True).fill("rf")
            target.click()
            expect(dialog).to_be_hidden()
            expect(algorithm).to_contain_text("线性模型")

    def test_algorithm_filters_do_not_change_automatic_task(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        search = dialog.get_by_label("搜索算法")
        search.fill("rf")
        options = dialog.get_by_role("listbox").get_by_role("option")
        expect(options).to_have_count(2)
        self.click("回归")
        expect(options).to_have_count(1)
        search.fill("LinearSVC")
        expect(dialog.get_by_role("status")).to_contain_text("没有匹配的算法")
        self.click("重置筛选")
        expect(search).to_have_value("")
        search.fill("knn 分类")
        search.press("Enter")
        expect(page.get_by_label("算法", exact=True)).to_contain_text("K 近邻分类")
        expect(page.get_by_label("预测任务", exact=True)).to_have_text("自动判断")

    def test_algorithm_filters_follow_model_capabilities(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        inputs = dialog.get_by_label("数据模态")
        expect(inputs).to_have_value("tabular")
        expect(
            inputs.get_by_role("option", name="图像（在训练面板切换）")
        ).to_be_disabled()
        search = dialog.get_by_label("搜索算法")
        choices = dialog.get_by_role("listbox").get_by_role("option")
        search.fill("图像")
        expect(dialog.get_by_role("status")).to_contain_text(
            "将「输入模态」设为「图像」"
        )
        search.fill("表格 scikit-learn rf")
        expect(choices).to_have_count(2)
        for task in ("二分类", "多分类"):
            self.click(task)
            expect(choices).to_have_count(1)
            expect(choices).to_contain_text("RandomForestClassifier")
        self.click("回归")
        expect(choices).to_contain_text("RandomForestRegressor")
        self.click("全部")
        for keyword in ("聚类", "KMeans"):
            search.fill(keyword)
            expect(dialog.get_by_role("status")).to_contain_text("选择「算法处理」")
        search.fill("目标检测")
        expect(dialog.get_by_role("status")).to_contain_text("暂未支持")
        self.click("重置筛选")
        search.fill("表格 sklearn 多分类 rf")
        expect(choices).to_have_count(1)
        search.press("Enter")
        expect(page.get_by_label("算法", exact=True)).to_contain_text("随机森林分类")
        expect(page.get_by_label("预测任务", exact=True)).to_have_text("自动判断")

    def test_inspector_groups_and_actions(self):
        page = self.page
        self.node("fit").click()
        training = page.get_by_label("训练数据", exact=True)
        expect(training).to_be_hidden()
        page.locator(".incoming > summary").click()
        expect(training).to_have_value("prep.prepared")
        training.select_option("")
        expect(page.get_by_text("请连接上游拼图", exact=True)).to_be_visible()
        self.click("撤销")
        expect(training).to_have_value("prep.prepared")
        extra = page.locator(".extra > summary")
        seed = page.get_by_label("随机种子", exact=True)
        expect(seed).to_be_hidden()
        extra.click()
        seed.fill("43")
        seed.blur()
        extra.click()
        expect(extra).to_contain_text("已修改")
        self.click("撤销")
        expect(extra).not_to_contain_text("已修改")
        self.click("更多操作")
        expect(page.get_by_role("button", name="删除拼图")).to_be_visible()
        page.keyboard.press("Escape")
        expect(page.get_by_role("button", name="删除拼图")).to_be_hidden()
        expect(page.get_by_label("拼图名称", exact=True)).to_be_visible()

    def test_round_pieces(self):
        expect(self.node("report")).to_be_in_viewport(ratio=0.9)
        pieces = self.page.locator(".piece .piece-head")
        expect(pieces).to_have_count(5)
        for head in pieces.all():
            self.assertEqual(head.evaluate("e => [e.offsetWidth, e.offsetHeight]"), [148, 50])
            self.assertTrue(head.locator("strong").evaluate("e => e.scrollWidth <= e.clientWidth"))
        fit = self.node("fit")
        expect(fit.locator(".piece-head")).to_have_attribute("title", re.compile("线性模型"))
        expect(fit.locator(".source")).to_have_count(1)
        expect(fit.locator(".target")).to_have_count(1)
        for handle in fit.locator(".react-flow__handle").all():
            self.assertTrue(handle.evaluate("e => e.offsetWidth >= 16 && e.offsetHeight >= 16"))

    def test_move_and_connect_then_refresh(self):
        page = self.page
        # 等最右侧的拼图进入画布，避免自动居中改变拖动起点。
        expect(self.node("report")).to_be_in_viewport(ratio=0.9)
        head = self.node("source").locator(".piece-head")
        rect = head.bounding_box()
        x, y = rect["x"] + 25, rect["y"] + 20
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 40, y - 50, steps=12)
        page.mouse.up()
        expect(head).to_be_visible()
        self.assertLess(head.bounding_box()["y"], rect["y"] - 20)
        self.node("split").click()
        self.click("添加拼图")
        self.click("取前几行")
        expect(page.get_by_label("原始表格", exact=True)).to_have_value("")
        self.drag_port("source", "firstrows")
        self.node("firstrows").click()
        entry = page.get_by_label("原始表格", exact=True)
        if not entry.is_visible():
            page.locator(".incoming > summary").click()
        expect(entry).to_have_value("source.output")
        page.reload()
        self.node("firstrows").click()
        if not entry.is_visible():
            page.locator(".incoming > summary").click()
        expect(entry).to_have_value("source.output")

    def test_history_and_saved_drafts_from_template_links(self):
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
        expect(page.get_by_label("工作流起点")).to_have_count(0)
        page.goto("https://gml.test/?template=local")
        expect(page.get_by_label("数据文件", exact=True)).to_be_visible()
        page.goto("https://gml.test/?template=sklearn")
        self.node("split").click()
        expect(folds).to_have_value("3")

    def test_add_multiple_inputs(self):
        self.click("添加拼图")
        self.page.get_by_placeholder("搜索拼图或功能").fill("合并列")
        self.page.get_by_role("button", name="合并列").first.click()
        slots = self.page.get_by_label(re.compile(r"^数据表 \d+"))
        expect(slots).to_have_count(2)
        self.click("添加输入")
        expect(slots).to_have_count(3)
        merge = self.node("merge")
        expect(merge.locator(".outline")).to_have_attribute("height", "50")
        expect(merge.locator(".target")).to_have_count(1)
        self.page.get_by_label("数据表 1").select_option("fit.predictions")
        self.page.get_by_label("数据表 2").select_option("split.second")
        expect(self.node("split").locator(".source")).to_have_count(1)
        expect(merge.locator(".target")).to_have_count(1)
        self.click("撤销")
        expect(self.page.get_by_label("数据表 2")).to_have_value("")
        expect(self.page.get_by_label("数据表 1")).to_have_value("fit.predictions")

    def test_resize_merge_inputs_and_drag_when_full(self):
        self.click("添加拼图")
        self.page.get_by_placeholder("搜索拼图或功能").fill("合并列")
        self.page.get_by_role("button", name="合并列").first.click()
        panel = self.page.get_by_role("complementary", name="拼图详情")
        slots = panel.get_by_label(re.compile(r"^数据表 \d+$"))
        expect(slots).to_have_count(2)
        expect(panel.get_by_role("button", name=re.compile("^移除数据表"))).to_have_count(0)
        self.click("添加数据表")
        expect(slots.nth(2)).to_be_disabled()
        self.click("移除数据表 3")
        expect(slots).to_have_count(2)
        slots.first.select_option("split.first")
        slots.nth(1).select_option("split.second")
        self.drag_port("source", "merge")
        expect(slots.nth(2)).to_have_value("source.output")
        slots.nth(2).select_option("")
        expect(slots).to_have_count(3)
        expect(slots.nth(2)).to_have_value("")
        self.drag_port("source", "merge")
        expect(slots.nth(2)).to_have_value("source.output")
        self.click("添加数据表")
        expect(slots).to_have_count(4)
        slots.nth(3).select_option("fit.predictions")
        self.click("移除数据表 3")
        expect(slots).to_have_count(3)
        expect(slots.nth(2)).to_have_value("fit.predictions")
        self.click("撤销")
        expect(slots.nth(2)).to_have_value("source.output")
        expect(slots.nth(3)).to_have_value("fit.predictions")
        self.page.reload()
        self.node("merge").click()
        expect(slots).to_have_count(4)
        expect(slots.nth(2)).to_have_value("source.output")
        self.node("fit").click()
        expect(panel.get_by_role("button", name="添加数据表")).to_have_count(0)


if __name__ == "__main__":
    unittest.main()
