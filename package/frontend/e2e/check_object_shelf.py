"""对象栏和实际运行共用工作区。镜像换版本不影响另一块镜像。"""

from playwright.sync_api import expect

from check_group_interface import expose_depth, wrap
from check_model_parameters import choose, enter
from check_run import ServiceCase


class ObjectShelfTests(ServiceCase):
    def run_and_close(self):
        self.click("全部运行")
        expect(self.result).to_be_visible(timeout=60_000)
        self.click("关闭结果")

    def test_rename_drag_and_run_after_restart(self):
        page = self.page
        self.node("fit").click()
        choose(page, "RandomForestClassifier")
        self.run_and_close()
        self.click("对象栏")
        self.click("添加镜像 数据切片二 · v1")
        expect(self.node("data")).to_contain_text("数据切片二")
        self.click("对象栏")
        self.click("模型对象")
        row = page.get_by_role("button", name="随机森林分类 · v1", exact=True)
        pane = page.locator(".react-flow__pane")
        box = pane.bounding_box()
        row.drag_to(
            pane, target_position={"x": box["width"] * 0.7, "y": box["height"] * 0.8}
        )
        mirror = self.node("model")
        expect(mirror).to_contain_text("v1")
        self.click("对象栏")
        self.click("模型对象")
        row.click()
        page.keyboard.press("F2")
        field = page.get_by_label("对象名称", exact=True)
        field.fill("基准模型")
        field.press("Enter")
        expect(mirror).to_contain_text("基准模型")
        self.click("关闭对象栏")
        self.click("添加拼图")
        self.click("预测新数据")
        page.get_by_label("要预测的数据", exact=True).select_option("data.output")
        page.once("dialog", lambda dialog: dialog.accept())
        with page.expect_response("**/api/reset") as reset:
            self.click("重启内核")
        self.assertTrue(reset.value.ok)
        page.reload()
        expect(mirror).to_contain_text("基准模型", timeout=15_000)
        self.node("infer").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("30 行", timeout=60_000)
        self.click("运行记录")
        executed = self.result.locator("section").filter(has_text="本次执行")
        expect(executed.locator("code")).to_have_count(3)
        for key in ("data", "model", "infer"):
            expect(executed.get_by_text(key, exact=True)).to_be_visible()

    def test_versions_of_published_model(self):
        page = self.page
        expose_depth(self, wrap(self))
        enter(page, "拼图名称", "花种识别")
        page.get_by_label("自定义模型出口").select_option("fit.fitted")
        self.click("保存到拼图库")
        enter(page, "树深上限", "4")
        self.run_and_close()
        self.click("对象栏")
        self.click("模型对象")
        expect(page.get_by_role("heading", name="内置模型")).to_have_count(0)
        expect(page.get_by_role("heading", name="自定义模型")).to_be_visible()
        self.click("添加镜像 花种识别 · v1")
        self.click("创建副本")
        self.node("group").click()
        enter(page, "树深上限", "8")
        self.run_and_close()
        self.node("model2").click()
        versions = page.get_by_role("combobox", name="引用版本")
        expect(versions.locator("option")).to_have_count(2)
        versions.select_option(label="v2")
        expect(self.node("model2")).to_contain_text("v2")
        expect(self.node("model")).to_contain_text("v1")
        self.click("定位来源")
        expect(page.get_by_label("树深上限", exact=True)).to_have_value("8")
        self.node("model").click()
        page.keyboard.press("Delete")
        self.click("对象栏")
        self.click("模型对象")
        self.click("添加镜像 花种识别 · v1")
        expect(self.node("model")).to_contain_text("v1")
