"""跳过中间拼图时保留选区，补选后再封装。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase


class GroupSelectionTests(CanvasCase):
    def select_gap(self):
        self.node("split").click()
        self.node("fit").click(modifiers=["Control"])
        self.board = self.page.locator(".react-flow")
        # 记录实际启动次数，避免用固定延时捕捉短暂的晃动。
        self.board.evaluate("""board => {
            const animate = board.animate
            board.dataset.shakes = '0'
            board.animate = (...args) => {
                board.dataset.shakes = String(Number(board.dataset.shakes) + 1)
                return animate.apply(board, args)
            }
        }""")
        self.alert = self.page.get_by_role("alert")
        self.undo = self.page.get_by_role("button", name="撤销", exact=True)

    def expect_gap(self, shakes):
        expect(self.alert).to_contain_text("处理特征")
        expect(self.board).to_have_attribute("data-shakes", str(shakes))
        expect(self.page.locator(".piece.active")).to_have_count(2)
        expect(self.node("group")).to_have_count(0)
        expect(self.undo).to_be_disabled()

    def test_shortcut_retries_then_selects_missing_piece(self):
        self.select_gap()
        for attempt in (1, 2):
            self.page.keyboard.press("Control+g")
            self.expect_gap(attempt)
        self.alert.get_by_role("button", name="补选").click()
        expect(self.alert).not_to_be_visible()
        expect(self.page.locator(".piece.active")).to_have_count(3)
        expect(self.node("prep").locator(".piece.active")).to_be_visible()
        expect(self.undo).to_be_disabled()
        self.click("封装为组合拼图")
        expect(self.node("group")).to_be_visible()
        self.click("撤销")
        expect(self.node("prep")).to_be_visible()
        expect(self.undo).to_be_disabled()

    def test_toolbar_and_menu_respect_reduced_motion(self):
        self.page.emulate_media(reduced_motion="reduce")
        self.select_gap()
        self.click("封装为组合拼图")
        self.expect_gap(0)
        self.page.keyboard.press("Escape")
        expect(self.alert).not_to_be_visible()
        self.node("split").click(button="right")
        self.page.get_by_role("menuitem", name="封装为组合拼图", exact=True).click()
        self.expect_gap(0)
