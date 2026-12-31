"""在隔离的无头浏览器中验证拼图和文本的剪贴板操作。"""

from threading import Thread
import unittest

from playwright.sync_api import expect, sync_playwright

from check_canvas import CanvasCase
from check_run import create_server


class ClipboardTests(CanvasCase):
    def setUp(self):
        playwright = self.enterContext(sync_playwright())
        browser = playwright.chromium.launch(headless=True)
        self.addCleanup(browser.close)
        self.context = browser.new_context(service_workers="block")
        self.addCleanup(self.context.close)
        self.page = self.open_canvas("sklearn")

    def open_canvas(self, template):
        server = self.enterContext(create_server(port=0))
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        page = self.context.new_page()
        page.bring_to_front()
        page.goto(f"http://{server.address}/?template={template}")
        # React Flow 完成首次尺寸测量后，拼图才可见并能接收点击。
        expect(page.locator('.react-flow__node[data-id="source"]')).to_be_visible(
            timeout=15_000
        )
        return page

    def nodes(self, count):
        expect(self.page.locator(".react-flow__node")).to_have_count(count)
        return self.page.evaluate(
            "() => JSON.parse(localStorage.getItem('gml.canvas.sklearn')).nodes"
        )

    def test_copy_from_local_to_sklearn_on_another_port(self):
        before = self.nodes(5)
        local = self.open_canvas("local")
        local.locator('.react-flow__node[data-id="source"]').click()
        local.get_by_role("button", name="添加拼图", exact=True).click()
        local.get_by_role("button", name="取前几行", exact=True).click()
        local.locator('.react-flow__node[data-id="source"]').click()
        local.locator('.react-flow__node[data-id="firstrows"]').click(
            modifiers=["Control"]
        )
        expect(local.locator(".piece.active")).to_have_count(2)
        local.keyboard.press("Control+c")
        expect(local.get_by_text("已复制 2 块拼图")).to_be_visible()
        self.page.bring_to_front()
        self.page.keyboard.press("Control+v")
        after = self.nodes(7)
        added = {node["type"]: key for key, node in after.items() if key not in before}
        head = after[added["table.FirstRows@1"]]
        self.assertEqual(head["inputs"]["data"], added["dataset.File@1"])
        self.page.keyboard.press("Control+z")
        self.assertEqual(self.nodes(5), before)

    def test_cut_and_paste_preserve_only_internal_links(self):
        before = self.nodes(5)
        self.node("split").click()
        self.node("prep").click(modifiers=["Control"])
        self.page.keyboard.press("Control+x")
        cut = self.nodes(3)
        self.assertNotIn("data", cut["fit"].get("inputs", {}))
        self.page.keyboard.press("Control+v")
        after = self.nodes(5)
        added = {node["type"]: key for key, node in after.items() if key not in cut}
        split = added["table.Split@1"]
        self.assertFalse(after[split].get("inputs"))
        self.assertEqual(
            after[added["table.Prepare@1"]]["inputs"],
            {"data": f"{split}.first", "other": f"{split}.second"},
        )
        self.page.keyboard.press("Control+z")
        self.assertEqual(self.nodes(3), cut)
        self.page.keyboard.press("Control+z")
        self.assertEqual(self.nodes(5), before)

    def test_text_editing_and_plain_text_paste_leave_graph_alone(self):
        before = self.nodes(5)
        self.node("source").click()
        self.page.keyboard.press("Control+c")
        self.click("添加拼图")
        search = self.page.get_by_placeholder("搜索拼图或功能")
        search.fill("普通文本")
        search.press("Control+a")
        search.press("Control+x")
        expect(search).to_have_value("")
        search.press("Control+v")
        expect(search).to_have_value("普通文本")
        search.press("Control+a")
        search.press("Control+c")
        self.click("关闭拼图库")
        self.node("source").click()
        self.page.keyboard.press("Control+v")
        self.assertEqual(self.nodes(5), before)
        expect(
            self.page.get_by_role("button", name="撤销", exact=True)
        ).to_be_disabled()

    def test_dangling_reference_cannot_bind_to_existing_source(self):
        before = self.nodes(5)
        self.click("添加拼图")
        search = self.page.get_by_placeholder("搜索拼图或功能")
        search.fill(
            '{"schemaVersion":1,"nodes":{"p":{"type":"table.FirstRows@1","inputs":{"data":"source"}}}}'
        )
        search.press("Control+a")
        search.press("Control+c")
        self.click("关闭拼图库")
        self.page.keyboard.press("Control+v")
        expect(self.page.get_by_role("alert")).to_contain_text("source")
        self.assertEqual(self.nodes(5), before)


if __name__ == "__main__":
    unittest.main()
