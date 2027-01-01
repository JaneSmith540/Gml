"""从组合外侧配置端口和参数，检查接线、实际参数和执行结果。"""

import json
import re

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter
from check_run import ServiceCase


def wrap(case):
    case.node("fit").click()
    choose(case.page, "RandomForestClassifier")
    case.node("prep").click(modifiers=["Control"])
    case.click("封装为组合拼图")
    case.click("设置公开项")
    return case.page.get_by_role("dialog", name="设置公开项")


def expose_depth(case, dialog):
    case.click("参数")
    dialog.get_by_label("公开 训练模型 · 算法", exact=True).check()
    dialog.get_by_label("搜索公开项").fill("max_depth")
    dialog.get_by_label("公开 训练模型 · 树的最大深度").check()
    dialog.get_by_label("训练模型 · 树的最大深度 的对外名称").fill("树深上限")
    case.click("应用")


class InterfaceTests(CanvasCase):
    def check_outputs(self, count, prediction_name):
        self.click("设置公开项")
        self.click("输出")
        dialog = self.page.get_by_role("dialog", name="设置公开项")
        expect(dialog.get_by_role("checkbox", checked=True)).to_have_count(count)
        expect(dialog.get_by_label("训练模型 · 预测表 的对外名称")).to_have_value(prediction_name)
        self.click("取消")

    def test_rename_ports_preserves_wiring_and_undo(self):
        page = self.page
        dialog = wrap(self)
        expect(dialog.get_by_label("公开 处理特征 · 学习规则的数据")).to_be_disabled()
        dialog.get_by_label("处理特征 · 学习规则的数据 的对外名称").fill("训练集")
        self.click("输出")
        expect(dialog.get_by_label("公开 训练模型 · 预测表")).to_be_disabled()
        dialog.get_by_label("公开 处理特征 · 已学到的处理规则").uncheck()
        dialog.get_by_label("训练模型 · 预测表 的对外名称").fill("验证集预测")
        self.click("应用")
        group = self.node("group")
        self.click("设置公开项")
        expect(dialog.get_by_label("处理特征 · 学习规则的数据 的对外名称")).to_have_value("训练集")
        self.click("取消")
        expect(group.locator(".source")).to_have_count(1)
        self.check_outputs(2, "验证集预测")
        expect(page.locator(".react-flow__edge")).to_have_count(4)
        page.keyboard.press("Control+z")
        self.check_outputs(3, "")
        page.keyboard.press("Control+y")
        self.check_outputs(2, "验证集预测")
        self.node("report").click()
        page.locator(".incoming > summary").click()
        source = page.get_by_label("含实际值和预测值的表格", exact=True)
        expect(source.locator("option:checked")).to_contain_text("验证集预测")
        source.select_option("")
        self.drag_port("group", "report")
        expect(source).to_have_value("fit.predictions")
        group.click()
        self.click("设置公开项")
        self.click("恢复默认")
        self.click("取消")
        self.check_outputs(2, "验证集预测")
        self.click("设置公开项")
        self.click("恢复默认")
        self.click("应用")
        self.check_outputs(3, "")
        self.node("report").click()
        expect(source.locator("option:checked")).to_contain_text("训练模型 · 预测表")

    def test_invalid_name_keeps_other_edits_in_dialog(self):
        dialog = wrap(self)
        self.click("输出")
        name = dialog.get_by_label("训练模型 · 训练好的模型 的对外名称")
        name.fill("分类模型")
        checkbox = dialog.get_by_label("公开 训练模型 · 训练好的模型")
        checkbox.uncheck()
        checkbox.check()
        expect(name).to_have_value("分类模型")
        invalid = dialog.get_by_label("训练模型 · 预测表 的对外名称")
        invalid.fill("预测\u200b结果")
        self.click("应用")
        expect(dialog.get_by_role("alert")).to_contain_text("可显示字符")
        expect(name).to_have_value("分类模型")
        invalid.fill("预测结果")
        self.click("应用")
        model = self.page.get_by_label("自定义模型出口")
        expect(model.get_by_role("option", name="分类模型", exact=True)).to_have_count(1)

    def test_published_scaling_method(self):
        page = self.page
        dialog = wrap(self)
        self.click("参数")
        dialog.get_by_label("公开 处理特征 · 标准化方法", exact=True).check()
        self.click("应用")
        method = page.get_by_role("combobox", name="标准化方法", exact=True)
        method.select_option("minmax")
        self.click("进入子画布")
        self.node("prep").click()
        expect(method).to_have_value("minmax")

    def test_published_fields_follow_selected_model_and_copy(self):
        page = self.page
        expose_depth(self, wrap(self))
        depth = page.get_by_label("树深上限", exact=True)
        expect(depth).to_be_visible()
        expect(page.locator(".tuning")).to_have_count(0)
        enter(page, "树深上限", "0")
        expect(page.get_by_role("alert")).to_contain_text("尚未应用")
        enter(page, "树深上限", "4")
        page.get_by_label("算法", exact=True).click()
        search = page.get_by_label("搜索算法")
        search.fill("LogisticRegression")
        search.press("Enter")
        expect(depth).to_have_count(0)
        self.click("撤销")
        expect(depth).to_have_value("4")
        self.click("创建副本")
        expect(self.node("group2")).to_be_visible()
        enter(page, "树深上限", "9")
        self.node("group").click()
        expect(depth).to_have_value("4")
        self.click("JSON")
        graph = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())
        self.assertEqual(graph["nodes"]["fit2"]["params"]["max_depth"], 9)
        self.assertEqual(graph["groups"]["group2"]["interface"]["params"]["fit2.max_depth"], "树深上限")


class InterfaceRunTests(ServiceCase):
    def test_edit_train_and_roundtrip_through_python(self):
        page = self.page
        expose_depth(self, wrap(self))
        enter(page, "树深上限", "8")
        self.click("全部运行")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible(timeout=60_000)
        self.click("关闭结果")
        self.click("Python")
        draft = page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(re.compile("max_depth=8"), timeout=30_000)
        draft.fill(draft.input_value().replace("max_depth=8", "max_depth=3"))
        self.click("应用到画布")
        # Python 转换是异步的。先核对已应用的值，再刷新检查草稿是否保存。
        depth = page.get_by_label("树深上限", exact=True)
        expect(depth).to_have_value("3", timeout=30_000)
        group = self.node("group")
        expect(group).to_be_visible()
        page.reload()
        group.click()
        expect(depth).to_have_value("3")
        group.dblclick()
        self.node("fit").click()
        page.locator(".extra > summary").click()
        expect(page.get_by_label("树的最大深度", exact=True)).to_have_value("3")
