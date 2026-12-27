"""封装只改变画布层级，内部拼图、参数和跨层连线仍可使用。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import choose, enter
from check_run import ServiceCase


class SubcanvasTests(CanvasCase):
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
        expect(edges).to_have_count(5)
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
        expect(edges).to_have_count(6)
        page.keyboard.press("Control+z")
        expect(group).to_contain_text("鸢尾花分类器")
        expect(edges).to_have_count(5)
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
        expect(page.locator(".react-flow__edge")).to_have_count(4)
        group.get_by_title("训练模型 · 预测表", exact=True).drag_to(
            report.get_by_title("含实际值和预测值的表格", exact=True)
        )
        expect(source).to_have_value("fit.predictions")
        expect(page.locator(".react-flow__edge")).to_have_count(5)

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
