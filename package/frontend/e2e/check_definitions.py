"""从拼图库调用同一组合，检查各自的定义版本、接线和运行缓存。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_group_interface import expose_depth, wrap
from check_model_parameters import enter
from check_run import ServiceCase


def save_classifier(case):
    expose_depth(case, wrap(case))
    enter(case.page, "拼图名称", "鸢尾花分类器")
    enter(case.page, "树深上限", "4")
    case.click("保存到拼图库")


def find_classifier(case):
    case.click("添加拼图")
    library = case.page.get_by_role("complementary", name="拼图库")
    library.get_by_placeholder("搜索拼图或功能").fill("鸢尾花")
    expect(library.get_by_role("heading", name="我的组合")).to_be_visible()
    return library.get_by_role("button", name="鸢尾花分类器", exact=True)


class DefinitionTests(CanvasCase):
    def test_detach_before_removing_definition(self):
        page = self.page
        save_classifier(self)
        item = find_classifier(self)
        remove = page.get_by_role("button", name="移除定义「鸢尾花分类器」")
        page.once("dialog", lambda dialog: dialog.accept())
        remove.click()
        expect(page.get_by_role("alert")).to_contain_text("解除关联")
        self.click("关闭提示")
        self.click("关闭拼图库")
        self.click("解除关联")
        expect(page.locator(".react-flow__edge")).to_have_count(4)
        find_classifier(self)
        page.once("dialog", lambda dialog: dialog.accept())
        remove.click()
        expect(item).to_have_count(0)
        self.click("关闭拼图库")
        self.click("撤销")
        expect(find_classifier(self)).to_be_visible()

    def test_publish_and_switch_one_call(self):
        page = self.page
        save_classifier(self)
        find_classifier(self).click()
        version = page.get_by_label("定义版本", exact=True)
        depth = page.get_by_label("树深上限", exact=True)
        expect(version).to_have_value("1")
        enter(page, "树深上限", "8")
        self.click("发布新版")
        expect(version).to_have_value("2")
        page.reload()
        self.node("group").click()
        expect(version).to_have_value("1")
        expect(depth).to_have_value("4")
        page.once("dialog", lambda dialog: dialog.accept())
        version.select_option("2")
        expect(depth).to_have_value("8")
        expect(page.locator(".react-flow__edge")).to_have_count(4)
        self.click("撤销")
        expect(version).to_have_value("1")
        expect(depth).to_have_value("4")
        find_classifier(self).click()
        expect(version).to_have_value("2")
        expect(depth).to_have_value("8")


class DefinitionRunTests(ServiceCase):
    def test_drag_connect_and_rerun_one_call(self):
        page = self.page
        save_classifier(self)
        item = find_classifier(self)
        pane = page.locator(".react-flow__pane")
        box = pane.bounding_box()
        item.drag_to(
            pane, target_position={"x": box["width"] * 0.75, "y": box["height"] * 0.8}
        )
        second = self.node("group2")
        expect(second).to_be_in_viewport()
        edges = page.locator(".react-flow__edge")
        expect(edges).to_have_count(4)
        self.drag_port("split", "group2")
        expect(page.get_by_role("menuitem")).to_have_text(["数据切片一", "数据切片二"])
        page.keyboard.press("Escape")
        expect(edges).to_have_count(4)
        for output in ("数据切片一", "数据切片二"):
            self.drag_port("split", "group2")
            page.get_by_role("menuitem", name=output, exact=True).click()
        expect(edges).to_have_count(6)
        expect(self.node("split").locator(".source")).to_have_count(1)
        expect(second.locator(".target")).to_have_count(1)
        self.click("全部运行")
        expect(self.result).to_be_visible(timeout=60_000)
        self.click("关闭结果")
        second.click()
        enter(page, "树深上限", "9")
        self.node("group").click()
        expect(page.get_by_label("树深上限", exact=True)).to_have_value("4")
        self.click("全部运行")
        expect(self.result).to_be_visible(timeout=60_000)
        self.click("运行记录")
        executed = self.result.locator("section").filter(has_text="本次执行")
        reused = self.result.locator("section").filter(has_text="复用结果")
        expect(executed.locator("code")).to_have_text(["fit2"])
        expect(reused.get_by_text("fit", exact=True)).to_be_visible()
        expect(reused.get_by_text("report", exact=True)).to_be_visible()
