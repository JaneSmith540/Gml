"""用全新浏览器重新打开项目，验证镜像和画布不依赖浏览器缓存。"""

from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from check_canvas import CanvasCase
from check_model_parameters import choose, enter
from check_run import create_server


class ProjectTests(CanvasCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = root / "花种识别"
        self.folder.mkdir()
        self.enterContext(patch("package.runtime.project.Path.home", return_value=root))
        playwright = self.enterContext(sync_playwright())
        self.browser = playwright.chromium.launch(headless=True)
        self.addCleanup(self.browser.close)

    @contextmanager
    def project(self, start="sklearn"):
        with create_server(project_directory=self.folder) as server:
            thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            page = self.page = self.browser.new_page(service_workers="block")
            page.set_default_timeout(10_000)
            self.result = page.get_by_role("region", name="运行结果")
            try:
                page.goto(f"http://{server.address}/?template={start}")
                expect(page.locator(".project-status")).to_contain_text("花种识别")
                yield page
            finally:
                page.close()
                server.shutdown()
                thread.join(5)

    def saved(self):
        expect(self.page.locator(".project-status")).to_contain_text("已保存到项目")

    def test_remove_profile_once_when_reopening_project(self):
        from package.runtime.project import Project

        with closing(Project(self.folder)) as project:
            project.drafts.save("local", 0, {
                "schemaVersion": 1,
                "nodes": {
                    "source": {"type": "dataset.File@1", "name": "我的源表"},
                    "stats": {"type": "table.Profile@1", "inputs": {"data": "source"}},
                },
            })
        for _ in range(2):
            with self.project("local"):
                expect(self.node("source")).to_contain_text("我的源表")
                expect(self.node("stats")).to_have_count(0)
                self.saved()
        with closing(Project(self.folder)) as project:
            saved = project.drafts.load("local")
            self.assertEqual(saved["revision"], 2)
            self.assertEqual(list(saved["graph"]["nodes"]), ["source"])

    def train_classifier(self):
        self.click("全部运行")
        expect(self.result).to_be_visible(timeout=60_000)
        self.click("关闭结果")

    def connect_prediction(self):
        self.click("添加拼图")
        self.click("预测新数据")
        self.page.get_by_label("要预测的数据", exact=True).select_option("data.output")
        self.saved()

    def check_mirror_prediction(self):
        self.node("infer").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("30 行", timeout=60_000)
        self.click("更多预览操作")
        self.click("运行记录")
        executed = self.result.locator("section").filter(has_text="本次执行")
        expect(executed.locator("code")).to_have_count(3)
        for key in ("data", "model", "infer"):
            expect(executed.get_by_text(key, exact=True)).to_be_visible()

    def test_predict_from_saved_mirrors_in_a_new_browser(self):
        with self.project() as page:
            self.node("fit").click()
            choose(page, "RandomForestClassifier")
            self.train_classifier()
            self.click("对象栏")
            self.click("添加镜像 数据切片二 · v1")
            self.click("对象栏")
            self.click("模型对象")
            self.click("添加镜像 随机森林分类 · v1")
            self.connect_prediction()
            self.assertIsNone(
                page.evaluate("localStorage.getItem('gml.canvas.sklearn')")
            )

        with self.project() as page:
            expect(self.node("model")).to_contain_text("v1")
            self.check_mirror_prediction()

    def test_custom_model_mirror_keeps_first_version_after_retraining(self):
        with self.project("empty") as page:
            example = (
                Path(__file__).resolve().parents[3]
                / "examples/iris-classifier.gml.json"
            )
            self.click("JSON")
            with page.expect_file_chooser() as selected:
                self.click("导入 JSON")
            selected.value.set_files(example)
            expect(page.get_by_label("工作流 JSON 草稿")).to_have_value(
                example.read_text(encoding="utf-8")
            )
            self.click("应用到画布")
            group = self.node("group")
            group.click()
            expect(page.get_by_label("自定义模型出口")).to_have_value("fit.fitted")
            expect(page.get_by_label("树深上限")).to_have_value("6")
            self.click("保存到拼图库")
            self.train_classifier()

            self.click("对象栏")
            self.click("添加镜像 数据切片二 · v1")
            self.click("对象栏")
            self.click("模型对象")
            expect(page.get_by_role("heading", name="自定义模型")).to_be_visible()
            expect(page.get_by_role("heading", name="内置模型")).to_have_count(0)
            first = page.get_by_role("button", name="花种分类器 · v1", exact=True)
            expect(first).to_contain_text("RandomForestClassifier")
            pane = page.locator(".react-flow__pane")
            box = pane.bounding_box()
            first.drag_to(
                pane,
                target_position={"x": box["width"] * 0.7, "y": box["height"] * 0.8},
            )
            version = page.get_by_label("引用版本", exact=True)
            initial = version.input_value()
            self.assertTrue(initial)
            self.click("对象栏")
            self.click("模型对象")
            first.click()
            page.keyboard.press("F2")
            field = page.get_by_label("对象名称", exact=True)
            field.fill("基准模型")
            field.press("Enter")
            expect(self.node("model")).to_contain_text("基准模型")
            self.click("关闭对象栏")

            # 改动组合的公开参数，训练新版本，保留创建于改名和重训之前的镜像。
            group.click()
            enter(page, "树深上限", "8")
            self.train_classifier()
            self.node("model").click()
            expect(version).to_have_value(initial)
            expect(version.locator("option")).to_have_count(2)
            self.connect_prediction()

        with self.project("empty") as page:
            self.node("model").click()
            version = page.get_by_label("引用版本", exact=True)
            expect(version).to_have_value(initial)
            expect(version.locator("option")).to_have_text(["v1 · 基准模型", "v2"])
            expect(page.get_by_text("组合定义第 1 版", exact=True)).to_be_visible()
            self.check_mirror_prediction()

    def test_failed_save_and_load_preserve_edits_until_retry(self):
        with self.project("local") as page:
            page.route("**/api/project/save", lambda route: route.abort(), times=1)
            self.node("source").click()
            self.click("创建副本")
            expect(page.get_by_role("alert")).to_contain_text("画布未保存")
            self.click("重试保存")
            self.saved()
            page.route("**/api/project/load", lambda route: route.abort(), times=1)
            page.reload()
            expect(page.get_by_role("alert")).to_contain_text("无法打开项目画布")
            expect(self.node("source")).to_have_count(0)
            self.click("重新打开")
            expect(self.node("source")).to_be_visible()
            expect(self.node("source2")).to_be_visible()
            self.saved()

    def test_old_tab_cannot_replace_a_newer_draft(self):
        with self.project("local") as page:
            page.add_init_script("localStorage.setItem('gml.canvas.local', '旧草稿')")
            page.reload()
            expect(page.locator(".project-status")).to_be_visible()
            other = self.browser.new_page()
            self.addCleanup(other.close)
            other.goto(page.url)
            expect(other.locator(".project-status")).to_be_visible()
            with page.expect_file_chooser() as selected:
                self.click("选择本机文件")
            selected.value.set_files(
                {"name": "样本.csv", "mimeType": "text/csv", "buffer": b"a,b\n1,2\n"}
            )
            expect(page.locator(".chosen-file")).to_have_text("样本.csv")
            self.saved()
            self.assertEqual(
                page.evaluate("localStorage.getItem('gml.canvas.local')"), "旧草稿"
            )
            other.locator('.react-flow__node[data-id="source"]').click()
            other.keyboard.press("Delete")
            expect(other.get_by_role("alert")).to_contain_text("其他页面已保存")
            expect(other.get_by_role("button", name="导入工作流")).to_be_disabled()
            other.set_viewport_size({"width": 412, "height": 850})
            expect(other.locator(".project-status")).to_be_visible()
            expect(
                other.get_by_role("button", name="JSON").locator("svg")
            ).to_be_visible()
            self.assertLessEqual(
                other.evaluate("document.documentElement.scrollWidth"), 412
            )
            other.close()
        with self.project("local") as page:
            expect(self.node("source")).to_be_visible()
            expect(page.locator(".chosen-file")).to_have_text("样本.csv")
            self.click("运行至此")
            expect(self.result.get_by_role("cell", name="2", exact=True)).to_be_visible(
                timeout=60_000
            )
