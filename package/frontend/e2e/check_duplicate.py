"""快速创建副本后，组内连线指向副本，原图可以撤销恢复。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase


class DuplicateTests(CanvasCase):
    def test_duplicate_group(self):
        page = self.page
        self.node("split").click()
        self.node("prep").click(modifiers=["Control"])
        page.keyboard.press("Control+c")
        expect(page.get_by_text("已复制 2 块拼图")).to_be_visible()
        expect(self.node("prep2")).to_have_count(0)
        page.keyboard.press("Control+v")
        expect(self.node("prep2").locator(".piece.active")).to_be_visible()
        expect(self.node("split2").locator(".piece.active")).to_be_visible()
        self.node("prep2").click()
        expect(page.get_by_label("学习规则的数据", exact=True)).to_have_value(
            "split2.first"
        )
        page.keyboard.press("Control+z")
        expect(self.node("prep2")).to_have_count(0)
        expect(self.node("split").locator(".piece.active")).to_have_count(1)
        expect(self.node("prep").locator(".piece.active")).to_have_count(1)
        self.click("创建副本")
        expect(self.node("split2")).to_have_count(1)
        page.keyboard.press("Control+v")
        expect(self.node("prep3")).to_have_count(1)
