"""用真实的本机服务验证从画布运行到分页预览的流程。"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from playwright.sync_api import expect, sync_playwright

from check_canvas import CanvasCase

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from package.runtime.server import create_server


class ServiceCase(CanvasCase):
    use_directory = False
    use_output = False
    pieces_directory = None

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        server = create_server(
            port=0,
            pieces_directory=self.pieces_directory,
            directory=self.root if self.use_directory else None,
            output_directory=self.root if self.use_output else None,
        )
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        playwright = self.enterContext(sync_playwright())
        browser = playwright.chromium.launch(headless=True)
        self.addCleanup(browser.close)
        self.page = browser.new_page(service_workers="block")
        self.page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
        self.result = self.page.get_by_role("region", name="运行结果")


class UploadTests(ServiceCase):
    def test_select_refresh_and_rerun(self):
        self.page.get_by_label("工作流起点").select_option("local")
        with self.page.expect_file_chooser() as selected:
            self.click("选择本机文件")
        selected.value.set_files(
            {
                "name": "我的表.csv",
                "mimeType": "text/csv",
                "buffer": "编号,价格\n008,108\n".encode(),
            }
        )
        name = self.page.get_by_role("complementary").get_by_text(
            "我的表.csv", exact=True
        )
        expect(name).to_be_visible()
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="108", exact=True)).to_be_visible(
            timeout=60_000
        )
        self.page.reload()
        expect(name).to_be_visible()
        expect(self.result).not_to_be_visible()
        self.click("运行至此")
        expect(self.result).to_contain_text("复用 1")
        self.page.locator("summary").get_by_text("选择列…").click()
        self.click("编号")
        expect(self.result).not_to_be_visible()
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="008", exact=True)).to_be_visible()


class RunTests(ServiceCase):
    use_directory = True

    def test_run_reveals_invalid_advanced_field(self):
        self.node("source").click()
        page = self.page
        group = page.locator(".extra > summary")
        group.click()
        field = page.get_by_label("函数参数", exact=True)
        field.fill("{")
        group.click()
        expect(field).to_be_hidden()
        self.click("运行至此")
        expect(field).to_be_focused()
        expect(page.get_by_role("alert")).to_be_visible()
        expect(self.result).not_to_be_visible()

    def test_correct_scaling_formula_and_train(self):
        page = self.page
        self.node("prep").click()
        page.get_by_label("标准化方法", exact=True).select_option("custom")
        formula = page.get_by_label("标准化公式", exact=True)
        formula.fill("x / 0")
        formula.blur()
        self.click("运行至此")
        expect(page.get_by_role("alert")).to_contain_text("除零", timeout=60_000)
        formula.fill("2 * (x - min) / (max - min) - 1")
        formula.blur()
        self.node("report").click()
        self.click("运行至此")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible(timeout=60_000)

    def test_sklearn(self):
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 150 行", timeout=60_000)
        self.click("下一页")
        expect(self.result).to_contain_text("26–50 / 150 行")

        self.node("split").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 120 行")
        self.click("数据切片二")
        expect(self.result).to_contain_text("1–25 / 30 行")

        self.node("fit").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("特征列", timeout=30_000)
        self.page.get_by_label("运行目标").select_option("fit.predictions")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="预测值")).to_be_visible(
            timeout=30_000
        )
        self.click("运行记录")
        expect(
            self.result.get_by_text("fit.predictions", exact=True).last
        ).to_be_visible()
        expect(self.result).to_contain_text("本次执行 · 1")
        self.node("report").click()
        self.click("运行至此")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible()

        self.page.once("dialog", lambda dialog: dialog.accept())
        self.click("重启内核")
        expect(self.result).not_to_be_visible()

    def test_local(self):
        (self.root / "样本.csv").write_text("分数\n10\n30\n", encoding="utf-8")
        self.page.get_by_label("工作流起点").select_option("local")
        field = self.page.get_by_label("数据文件", exact=True)
        field.fill("找不到.csv")
        field.blur()
        self.click("运行至此")
        expect(self.page.get_by_role("alert")).to_contain_text(
            "找不到.csv", timeout=60_000
        )
        field.fill("样本.csv")
        field.blur()
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="30", exact=True)).to_be_visible()


if __name__ == "__main__":
    unittest.main()
