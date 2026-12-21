"""鼠标和键盘操作同一套画布菜单。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class MenuTests(ServiceCase):
    def item(self, label):
        return self.page.get_by_role("menuitem", name=label, exact=True)

    def test_menu_selects_target_and_preserves_group(self):
        page = self.page
        self.node("split").click(button="right")
        self.item("重命名").click()
        name = page.get_by_label("拼图名称")
        expect(name).to_be_focused()
        name.fill("划分样本")
        name.press("Enter")
        expect(self.node("split")).to_contain_text("划分样本")
        self.node("prep").click(modifiers=["Control"])
        self.node("split").click(button="right")
        expect(self.item("重命名")).to_have_count(0)
        page.keyboard.press("End")
        expect(self.item("删除")).to_be_focused()
        page.keyboard.press("Escape")
        expect(page.get_by_role("menu")).not_to_be_visible()
        expect(page.locator(".piece.active")).to_have_count(2)
        self.node("prep").click(button="right")
        self.item("删除").click()
        expect(self.node("prep")).to_have_count(0)
        expect(self.node("split")).to_have_count(0)
        page.keyboard.press("Control+z")
        expect(page.locator(".piece.active")).to_have_count(2)
        self.node("profile").click(button="right")
        self.item("创建副本").click()
        expect(self.node("profile2")).to_have_count(1)
        expect(page.locator(".piece")).to_have_count(7)

    def test_menu_clipboard_and_blank_canvas(self):
        page = self.page
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        self.node("source").click(button="right")
        self.item("复制").click()
        expect(page.get_by_text("已复制 1 块拼图", exact=False).first).to_be_visible()
        page.get_by_label("工作流起点").select_option("empty")
        page.mouse.click(1200, 680, button="right")
        menu = page.get_by_role("menu")
        expect(menu).to_be_visible()
        rect = menu.bounding_box()
        self.assertLessEqual(rect["x"] + rect["width"], 1280)
        self.assertLessEqual(rect["y"] + rect["height"], 720)
        self.item("粘贴").click()
        expect(self.node("source")).to_have_count(1)
        self.node("source").click(button="right")
        self.item("运行至此").click()
        expect(self.result).to_contain_text("150 行", timeout=60_000)
        self.click("关闭结果")
        self.node("source").click(button="right")
        self.item("剪切").click()
        expect(self.node("source")).to_have_count(0)
        page.keyboard.press("Control+z")
        expect(self.node("source")).to_have_count(1)

    def test_disconnect_from_edge_menu(self):
        page = self.page
        paths = page.locator(".react-flow__edge-interaction")
        expect(paths).to_have_count(6)
        # 水平线的包围框高度为零，沿 SVG 路径定位可点击的中点。
        point = paths.first.evaluate("""path => {
          const mid = path.getPointAtLength(path.getTotalLength() / 2)
          const point = mid.matrixTransform(path.getScreenCTM())
          return { x: point.x, y: point.y }
        }""")
        page.mouse.click(point["x"], point["y"], button="right")
        self.item("断开连线").click()
        expect(paths).to_have_count(5)
        page.keyboard.press("Control+z")
        expect(paths).to_have_count(6)

    def test_cut_keeps_selection_when_clipboard_denied(self):
        page = self.page
        page.evaluate("""() => {
          navigator.clipboard.writeText = async () => { throw new DOMException('denied','NotAllowedError') }
        }""")
        self.node("prep").click(button="right")
        self.item("剪切").click()
        expect(page.get_by_role("alert")).to_contain_text("已保留选区")
        expect(self.node("prep").locator(".piece.active")).to_have_count(1)
        expect(page.get_by_role("button", name="撤销", exact=True)).to_be_disabled()

    def test_delayed_cut_does_not_overwrite_an_edit(self):
        page = self.page
        page.evaluate("""() => {
          navigator.clipboard.writeText = () => new Promise(resolve => { window.finishCopy = resolve })
        }""")
        self.node("prep").click(button="right")
        self.item("剪切").click()
        self.node("split").click()
        self.click("创建副本")
        expect(self.node("split2")).to_have_count(1)
        page.evaluate("() => window.finishCopy()")
        expect(self.node("prep")).to_have_count(1)
        expect(self.node("split2").locator(".piece.active")).to_have_count(1)
