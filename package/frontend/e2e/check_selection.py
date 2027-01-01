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
        expect(selected).to_have_count(5)
        expect(page.get_by_role("button", name="撤销", exact=True)).to_be_disabled()
        page.keyboard.press("Delete")
        expect(page.locator(".piece")).to_have_count(0)
        page.keyboard.press("Control+z")
        expect(selected).to_have_count(5)
        page.keyboard.press("Control+y")
        expect(page.locator(".piece")).to_have_count(0)
        page.keyboard.press("Control+z")
        page.keyboard.press("Escape")
        expect(selected).to_have_count(0)

    def box_select_split_and_prep(self):
        page = self.page
        expect(self.node("report")).to_be_in_viewport(ratio=0.9)
        viewport = page.locator(".react-flow__viewport")
        transform = viewport.evaluate("e => e.style.transform")
        first = self.node("split").bounding_box()
        last = self.node("prep").bounding_box()
        page.keyboard.down("Control")
        page.mouse.move(first["x"] - 20, first["y"] - 20)
        page.mouse.down()
        page.mouse.move(last["x"] + last["width"] + 20, last["y"] + last["height"] + 20, steps=12)
        expect(page.locator(".react-flow__selection")).to_be_visible()
        page.mouse.up()
        expect(page.locator(".piece.active")).to_have_count(2)
        self.assertEqual(viewport.evaluate("e => e.style.transform"), transform)

    def test_ctrl_box_select_delete_and_undo(self):
        page = self.page
        self.box_select_split_and_prep()
        # 保持按住 Ctrl，在框内取消选中一块，再点一次把它选回来。
        self.node("split").click()
        expect(page.locator(".piece.active")).to_have_count(1)
        self.node("split").click()
        page.keyboard.up("Control")
        for key in ("split", "prep"):
            expect(self.node(key).locator(".piece.active")).to_be_visible()
        page.keyboard.press("Delete")
        expect(page.locator(".piece")).to_have_count(3)
        for key in ("split", "prep"):
            expect(self.node(key)).to_have_count(0)
        page.keyboard.press("Control+z")
        expect(page.locator(".piece")).to_have_count(5)
        for key in ("split", "prep"):
            expect(self.node(key).locator(".piece.active")).to_be_visible()

    def test_adjust_box_selection_with_small_pointer_movements(self):
        page = self.page
        self.box_select_split_and_prep()
        page.keyboard.up("Control")

        def toggle(key, release_key_first):
            rect = self.node(key).bounding_box()
            x, y = rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2
            page.keyboard.down("Control")
            page.mouse.move(x, y)
            page.mouse.down()
            # 模拟手指按下和抬起时的轻微移动，不能把点选当成新一轮框选。
            page.mouse.move(x + 2, y + 1)
            expect(page.locator(".react-flow__selection")).to_have_count(0)
            if release_key_first:
                page.keyboard.up("Control")
            page.mouse.up()
            if not release_key_first:
                page.keyboard.up("Control")

        toggle("split", release_key_first=True)
        expect(page.locator(".piece.active")).to_have_count(1)
        expect(self.node("prep").locator(".piece.active")).to_be_visible()
        toggle("fit", release_key_first=False)
        expect(page.locator(".piece.active")).to_have_count(2)
        for key in ("prep", "fit"):
            expect(self.node(key).locator(".piece.active")).to_be_visible()
        expect(page.get_by_role("button", name="撤销", exact=True)).to_be_disabled()
        page.keyboard.press("Control+c")
        expect(page.get_by_text("已复制 2 块拼图")).to_be_visible()
        expect(page.locator(".piece")).to_have_count(5)
        page.keyboard.press("Control+v")
        expect(page.locator(".piece")).to_have_count(7)
        for key in ("prep2", "fit2"):
            expect(self.node(key).locator(".piece.active")).to_be_visible()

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
