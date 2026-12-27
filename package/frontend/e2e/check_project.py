"""用全新浏览器重新打开项目，验证镜像和画布不依赖浏览器缓存。"""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from check_canvas import CanvasCase
from check_model_parameters import choose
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

    def test_predict_from_saved_mirrors_in_a_new_browser(self):
        with self.project() as page:
            self.node("fit").click()
            choose(page, "RandomForestClassifier")
            self.click("全部运行")
            expect(self.result).to_be_visible(timeout=60_000)
            self.click("关闭结果")
            self.click("对象栏")
            self.click("添加镜像 数据切片二 · v1")
            self.click("对象栏")
            self.click("模型对象")
            self.click("添加镜像 随机森林分类 · v1")
            self.click("添加拼图")
            self.click("预测新数据")
            page.get_by_label("要预测的数据", exact=True).select_option("data.output")
            self.saved()
            self.assertIsNone(
                page.evaluate("localStorage.getItem('gml.canvas.sklearn')")
            )

        with self.project() as page:
            expect(self.node("model")).to_contain_text("v1")
            self.node("infer").click()
            self.click("运行至此")
            expect(self.result).to_contain_text("30 行", timeout=60_000)
            self.click("运行记录")
            executed = self.result.locator("section").filter(has_text="本次执行")
            expect(executed.locator("code")).to_have_count(3)
            for key in ("data", "model", "infer"):
                expect(executed.get_by_text(key, exact=True)).to_be_visible()

    def test_failed_save_and_load_preserve_edits_until_retry(self):
        with self.project("local") as page:
            page.route("**/api/project/save", lambda route: route.abort(), times=1)
            self.node("profile").click()
            page.keyboard.press("Delete")
            expect(page.get_by_role("alert")).to_contain_text("画布未保存")
            self.click("重试保存")
            self.saved()
            page.route("**/api/project/load", lambda route: route.abort(), times=1)
            page.reload()
            expect(page.get_by_role("alert")).to_contain_text("无法打开项目画布")
            expect(self.node("source")).to_have_count(0)
            self.click("重新打开")
            expect(self.node("source")).to_be_visible()
            expect(self.node("profile")).to_have_count(0)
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
            other.locator('.react-flow__node[data-id="profile"]').click()
            other.keyboard.press("Delete")
            expect(other.get_by_role("alert")).to_contain_text("其他页面已保存")
            expect(other.get_by_label("工作流起点")).to_be_disabled()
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
            expect(self.node("profile")).to_be_visible()
            expect(page.locator(".chosen-file")).to_have_text("样本.csv")
            self.click("运行至此")
            expect(self.result.get_by_role("cell", name="2", exact=True)).to_be_visible(
                timeout=60_000
            )
