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

    def export_bundle(self):
        self.click("导出")
        self.page.get_by_role("menuitem", name="运行包（ZIP）", exact=True).click()

    def assert_content_width(self, table):
        """放大面板后，短列仍按内容定宽。还原后面板也应收窄。"""
        expect(table).to_be_visible()
        width = table.bounding_box()["width"]
        self.click("最大化结果")
        expect(self.result.get_by_role("button", name="还原结果")).to_be_visible()
        self.assertAlmostEqual(table.bounding_box()["width"], width, delta=2)
        self.assertLess(width, self.result.bounding_box()["width"] - 40)
        self.click("还原结果")
        self.assertLess(self.result.bounding_box()["width"], self.page.locator(".board").bounding_box()["width"])


class UploadTests(ServiceCase):
    def test_select_refresh_and_rerun(self):
        self.start_local_table()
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

    def test_resize_result_and_restore_canvas(self):
        self.click("运行至此")
        handle = self.result.get_by_role("separator", name="调整预览高度")
        expect(handle).to_be_visible(timeout=60_000)
        canvas = self.page.locator(".board .react-flow")
        initial = self.result.bounding_box()["height"]
        available = canvas.bounding_box()["height"]
        bar = handle.bounding_box()
        x, y = bar["x"] + bar["width"] / 2, bar["y"] + bar["height"] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x, y - 100, steps=5)
        self.page.mouse.up()
        self.assertAlmostEqual(self.result.bounding_box()["height"], initial + 100, delta=1)
        self.assertAlmostEqual(canvas.bounding_box()["height"], available - 100, delta=1)
        self.click("最大化结果")
        expect(handle).to_be_hidden()
        self.click("还原结果")
        self.assertAlmostEqual(self.result.bounding_box()["height"], initial + 100, delta=1)
        handle.dblclick()
        self.assertAlmostEqual(self.result.bounding_box()["height"], initial, delta=1)

    def test_copy_visible_columns_with_full_precision(self):
        self.root.joinpath("样本.csv").write_text(
            "编号,分数甲,姓名,分数乙\n01,0.123456789,小李,3\n02,0.000000023,小王,4\n",
            encoding="utf-8",
        )
        self.start_local_table()
        field = self.page.get_by_label("数据文件", exact=True)
        field.fill("样本.csv")
        field.blur()
        self.click("运行至此")
        search = self.result.get_by_label("搜索列名")
        expect(search).to_be_visible(timeout=60_000)
        search.fill("分数")
        cells = self.result.get_by_role("cell")
        expect(cells).to_have_count(4)
        expect(cells.first).to_have_text("0.123457")
        expect(cells.first).to_have_attribute("title", "0.123456789")
        expect(cells.first).to_have_css("text-align", "right")
        expect(cells.nth(2)).not_to_have_text("0")
        # 筛选后列宽仍按内容计算，长短不同的数字按末位对齐。
        positions = cells.evaluate_all("""cells => cells.map(cell => {
            const box = cell.getBoundingClientRect()
            const range = document.createRange()
            range.selectNodeContents(cell.firstElementChild)
            const text = range.getBoundingClientRect()
            return {width: box.width, center: box.left + box.width / 2, left: text.left, right: text.right}
        })""")
        first = positions[0]
        self.assertLess(first["width"], 130)
        self.assertLess(positions[1]["left"] - first["right"], 100)
        self.assertAlmostEqual(first["center"], (first["left"] + first["right"]) / 2, delta=8)
        self.assertAlmostEqual(first["right"], positions[2]["right"], delta=1)
        self.page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        cells.first.click()
        self.page.keyboard.press("Control+c")
        expect(self.result).to_contain_text("已复制")
        self.assertEqual(self.page.evaluate("navigator.clipboard.readText()"), "0.123456789")
        cells.last.drag_to(cells.first)
        expect(self.result).to_contain_text("复制 2 行 × 2 列")
        self.click("复制选区")
        expect(self.result).to_contain_text("已复制")
        text = self.page.evaluate("navigator.clipboard.readText()")
        self.assertEqual(text.splitlines(), ["0.123456789\t3", "2.3e-8\t4"])
        cells.first.click()
        self.page.keyboard.press("Shift+ArrowRight")
        expect(self.result.locator("td[data-selected]")).to_have_count(2)
        self.page.keyboard.press("Escape")
        expect(self.result.get_by_role("button", name="复制选区")).to_be_hidden()

    def test_filter_columns_and_jump_to_row(self):
        self.click("运行至此")
        expect(self.result).to_contain_text("无缺失值", timeout=60_000)
        table = self.result.get_by_role("table", name="数据表")
        expect(table).not_to_contain_text("0 个缺失值")
        search = self.result.get_by_label("搜索列名")
        search.fill("width")
        expect(self.result).to_contain_text("匹配 2 列")
        position = self.result.get_by_role("spinbutton", name="表内行号")
        position.fill("73")
        position.press("Enter")
        expect(table.locator("tr[data-located=true] th")).to_have_text("73")
        expect(search).to_have_value("width")
        expect(table.get_by_role("columnheader")).to_have_count(3)
        self.page.set_viewport_size({"width": 390, "height": 844})
        expect(search).to_be_in_viewport()
        expect(self.result.get_by_role("button", name="下一页")).to_be_in_viewport()
        expect(self.result.get_by_role("button", name="更多预览操作")).to_be_in_viewport()

    def test_feature_summary_follows_selected_table(self):
        self.node("prep").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("120 行 · 4 个特征", timeout=60_000)
        self.result.get_by_label("预览表").select_option("valid")
        expect(self.result).to_contain_text("30 行 · 4 个特征")
        expect(self.result).to_contain_text("目标列 target")

        # 预览框贴合表格，右侧露出的画布可以直接拖动。
        panel = self.result.bounding_box()
        table = self.result.get_by_role("table", name="按规则处理的数据").bounding_box()
        self.assertLess(panel["width"] - table["width"], 25)
        board = self.page.locator(".board").bounding_box()
        x, y = board["x"] + board["width"] - 60, panel["y"] + panel["height"] / 2
        self.assertGreater(x - 40, panel["x"] + panel["width"])
        viewport = self.page.locator(".react-flow__viewport")
        before = viewport.get_attribute("style")
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x - 40, y - 30, steps=5)
        self.page.mouse.up()
        expect(viewport).not_to_have_attribute("style", before)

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
        self.result.get_by_label("预览表").select_option("second")
        expect(self.result).to_contain_text("1–25 / 30 行")

        self.node("fit").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("特征列", timeout=30_000)
        self.page.get_by_label("运行目标").select_option("fit.predictions")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="预测值")).to_be_visible(
            timeout=30_000
        )
        self.click("更多预览操作")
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
        self.start_local_table()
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
