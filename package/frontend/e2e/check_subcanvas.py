"""封装只改变画布层级，内部拼图、参数和跨层连线仍可使用。"""

import json
import re

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter
from check_run import ServiceCase


class SubcanvasTests(CanvasCase):
    def test_add_empty_group_then_build_inside(self):
        page = self.page
        self.clear_canvas()
        self.click("添加第一块拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("封装拼图")
        self.click("组合拼图")
        group = self.node("group")
        expect(group).to_be_visible()
        expect(group.locator(".react-flow__handle")).to_have_count(0)
        first = page.get_by_role("button", name="添加第一块拼图")
        expect(first).to_be_hidden()
        enter(page, "拼图名称", "我的分类器")
        page.reload()
        expect(group).to_contain_text("我的分类器")
        group.dblclick()
        expect(first).to_be_visible()
        first.click()
        self.click("训练模型")
        expect(self.node("fit")).to_be_visible()
        self.click("返回上层")
        expect(group.locator(".target")).to_have_count(1)
        self.click("设置公开项")
        for label in ("验证数据", "训练数据", "模型定义"):
            expect(page.get_by_label("公开 训练模型 · " + label, exact=True)).to_be_checked()
        self.click("输出")
        expect(page.get_by_label("公开 训练模型 · 预测表", exact=True)).to_be_checked()
        self.click("取消")
        expect(group.locator(".source")).to_have_count(1)
        group.dblclick()
        self.node("fit").click()
        page.keyboard.press("Delete")
        expect(first).to_be_visible()
        expect(page.get_by_label("画布路径")).to_contain_text("我的分类器")
        page.keyboard.press("Control+z")
        expect(self.node("fit")).to_be_visible()
        self.click("返回上层")
        page.reload()
        group.dblclick()
        expect(self.node("fit")).to_be_visible()

    def test_drag_empty_group_into_existing_workflow(self):
        page = self.page
        expect(self.node("report")).to_be_in_viewport(ratio=0.9)
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("画中画")
        pane = page.locator(".react-flow__pane")
        box = pane.bounding_box()
        page.get_by_role("button", name="组合拼图", exact=True).drag_to(
            pane, target_position={"x": box["width"] * 0.75, "y": box["height"] * 0.8}
        )
        group = self.node("group")
        expect(group).to_be_visible()
        group.dblclick()
        self.click("添加第一块拼图")
        self.click("取前几行")
        self.click("返回上层")
        self.drag_port("source", "group")
        expect(group.locator(".target")).to_have_count(1)
        expect(page.locator(".react-flow__edge")).to_have_count(5)
        group.dblclick()
        self.node("firstrows").click()
        page.locator(".incoming > summary").click()
        expect(page.get_by_label("原始表格", exact=True)).to_have_value("source.output")

    def test_box_selection_preserves_connections_and_undo(self):
        page = self.page
        expect(self.node("report")).to_be_in_viewport(ratio=0.9)
        # 按两块拼图的实际位置画选框，避开端口和外侧相邻拼图。
        first = self.node("prep").bounding_box()
        last = self.node("fit").bounding_box()
        page.keyboard.down("Shift")
        page.mouse.move(first["x"] - 20, first["y"] - 20)
        page.mouse.down()
        page.mouse.move(
            last["x"] + last["width"] + 20,
            last["y"] + last["height"] + 20,
            steps=12,
        )
        page.mouse.up()
        page.keyboard.up("Shift")
        expect(page.locator(".piece.active")).to_have_count(2)
        self.click("封装为组合拼图")
        group = self.node("group")
        expect(group).to_contain_text("组合拼图")
        expect(self.node("prep")).to_have_count(0)
        expect(self.node("fit")).to_have_count(0)
        # 两条来自划分数据的线和一条通往评估模型的线都应保留。
        edges = page.locator(".react-flow__edge")
        expect(edges).to_have_count(4)
        expect(group.locator(".target")).to_have_count(1)
        expect(self.node("split").locator(".source")).to_have_count(1)
        # 框选时的遮罩不能拦住紧接着的双击。
        group.dblclick()
        expect(self.node("prep")).to_be_visible()
        self.click("返回上层")
        enter(page, "拼图名称", "鸢尾花分类器")
        expect(group).to_contain_text("鸢尾花分类器")
        page.reload()
        expect(group).to_contain_text("鸢尾花分类器")
        group.click()
        self.click("解除封装")
        expect(group).to_have_count(0)
        expect(edges).to_have_count(4)
        expect(self.node("prep").locator(".target")).to_have_count(1)
        expect(self.node("split").locator(".source")).to_have_count(1)
        page.keyboard.press("Control+z")
        expect(group).to_contain_text("鸢尾花分类器")
        expect(edges).to_have_count(4)
        expect(group.locator(".target")).to_have_count(1)
        page.keyboard.press("Control+y")
        expect(self.node("fit")).to_be_visible()
        self.click("JSON")
        nodes = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())["nodes"]
        self.assertEqual(
            nodes["prep"]["inputs"], {"data": "split.first", "other": "split.second"}
        )
        self.assertEqual(nodes["fit"]["inputs"]["data"], "prep.prepared")
        self.assertEqual(nodes["report"]["inputs"]["data"], "fit.predictions")

    def test_connect_group_output_to_visible_piece(self):
        page = self.page
        self.node("prep").click()
        self.node("fit").click(modifiers=["Control"])
        page.keyboard.press("Control+g")
        group = self.node("group")
        expect(group).to_be_visible()
        report = self.node("report")
        report.click()
        page.locator(".incoming > summary").click()
        source = page.get_by_label("含实际值和预测值的表格", exact=True)
        expect(source).to_have_value("fit.predictions")
        expect(source.locator("option:checked")).to_contain_text("组合拼图")
        source.select_option("")
        expect(page.locator(".react-flow__edge")).to_have_count(3)
        self.drag_port("group", "report")
        expect(source).to_have_value("fit.predictions")
        expect(page.locator(".react-flow__edge")).to_have_count(4)

    def test_nested_edit_and_navigation(self):
        page = self.page
        self.node("split").click()
        self.node("prep").click(modifiers=["Control"])
        self.node("fit").click(modifiers=["Control"])
        page.keyboard.press("Control+g")
        expect(self.node("group")).to_be_visible()
        # 先点空白处收起侧栏，双击时第一次点击重新打开侧栏也不能丢掉第二次点击。
        pane = page.locator(".react-flow__pane")
        area = pane.bounding_box()
        pane.click(position={"x": area["width"] / 2, "y": area["height"] * 0.78})
        expect(page.locator(".piece.active")).to_have_count(0)
        self.node("group").dblclick()
        expect(self.node("source")).to_have_count(0)
        expect(self.node("split")).to_be_visible()
        self.node("prep").click()
        self.node("fit").click(modifiers=["Control"])
        page.keyboard.press("Control+g")
        expect(self.node("group2")).to_be_visible()
        self.click("进入子画布")
        expect(self.node("split")).to_have_count(0)
        expect(self.node("fit")).to_be_visible()
        self.click("添加拼图")
        self.click("取前几行")
        expect(self.node("firstrows")).to_be_visible()
        self.click("返回上层")
        expect(self.node("group2")).to_be_visible()
        expect(self.node("firstrows")).to_have_count(0)
        self.node("group2").dblclick()
        self.click("主画布")
        expect(self.node("group")).to_be_visible()
        expect(self.node("group2")).to_have_count(0)
        self.node("group").dblclick()
        self.node("group2").click()
        page.keyboard.press("Control+Shift+g")
        expect(self.node("group2")).to_have_count(0)
        expect(self.node("firstrows")).to_be_visible()
        expect(self.node("split")).to_be_visible()
        expect(self.node("source")).to_have_count(0)


class SubcanvasRunTests(ServiceCase):
    def test_empty_group_survives_python_and_clipboard(self):
        page = self.page
        self.click("添加拼图")
        self.click("组合拼图")
        group = self.node("group")
        expect(group).to_be_visible()
        page.keyboard.press("Control+c")
        expect(page.get_by_text("已复制 1 块拼图", exact=False)).to_be_visible()
        page.keyboard.press("Control+v")
        expect(self.node("group2")).to_be_visible()
        self.click("Python")
        draft = page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(re.compile("load_iris"), timeout=30_000)
        self.click("应用到画布")
        expect(self.node("group2")).to_be_visible()
        group.dblclick()
        self.click("添加第一块拼图")
        self.click("组合拼图")
        self.node("group3").dblclick()
        expect(page.get_by_role("button", name="添加第一块拼图")).to_be_visible()
        self.click("主画布")
        expect(self.node("group3")).to_have_count(0)
        expect(group).to_be_visible()

    def metrics(self):
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_have_value("report", timeout=60_000)
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible()
        return self.result.locator("dl").inner_text()

    def test_grouped_run_and_edit_model_in_subcanvas(self):
        page = self.page
        before = self.metrics()
        self.click("关闭结果")
        self.node("prep").click()
        self.node("fit").click(modifiers=["Control"])
        self.click("封装为组合拼图")
        self.assertEqual(self.metrics(), before)
        self.click("关闭结果")
        self.node("group").dblclick()
        self.node("fit").click()
        choose(page, "DecisionTreeClassifier")
        page.locator(".extra > summary").click()
        enter(page, "树的最大深度", "3")
        self.click("运行至此")
        expect(self.result).to_contain_text("DecisionTreeClassifier", timeout=60_000)
        self.click("关闭结果")
        self.click("返回上层")
        self.metrics()
        self.result.get_by_label("查看拼图结果").select_option("fit")
        expect(self.result).to_contain_text("DecisionTreeClassifier")
        self.click("JSON")
        graph = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())
        self.assertEqual(graph["nodes"]["fit"]["params"]["max_depth"], 3)
        self.assertEqual(set(graph["groups"]["group"]["members"]), {"prep", "fit"})
