"""确认选择、编辑和撤销对整组选中拼图生效。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase


class SelectionTests(CanvasCase):
    def test_selection_and_history(self):
        page = self.page
        selected = page.locator(".piece.active")
        self.node("source").click()
        self.node("split").click(modifiers=["Control"])
        expect(selected).to_have_count(2)
        self.node("split").click(modifiers=["Control"])
        expect(selected).to_have_count(1)
        page.keyboard.press("Control+a")
        expect(selected).to_have_count(6)
        expect(page.get_by_role("button", name="撤销", exact=True)).to_be_disabled()
        page.keyboard.press("Delete")
        expect(page.locator(".piece")).to_have_count(0)
        page.keyboard.press("Control+z")
        expect(selected).to_have_count(6)
        page.keyboard.press("Control+y")
        expect(page.locator(".piece")).to_have_count(0)
        page.keyboard.press("Control+z")
        page.keyboard.press("Escape")
        expect(selected).to_have_count(0)

    def test_move_group(self):
        self.node("split").click()
        self.node("prep").click(modifiers=["Control"])
        mouse = self.page.mouse
        head = self.node("split").locator(".piece-head")
        other = self.node("prep").locator(".piece-head")
        rect = head.bounding_box()
        original = other.bounding_box()["y"]
        x, y = rect["x"] + 18, rect["y"] + 18
        mouse.move(x, y)
        mouse.down()
        mouse.move(x, y + 55, steps=12)
        mouse.up()
        self.assertGreater(other.bounding_box()["y"], original + 35)
        self.page.keyboard.press("Control+z")
        expect(self.page.locator(".piece.active")).to_have_count(2)
        self.assertAlmostEqual(other.bounding_box()["y"], original, delta=2)
