"""检查单个凹口和凸扣的自动接线、分支与断开。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase


class DynamicPortTests(CanvasCase):
    def check_shape(self, key, inputs=1, outputs=1):
        node = self.node(key)
        expect(node.locator(".outline [data-inlet]")).to_have_count(inputs)
        expect(node.locator(".outline [data-outlet]")).to_have_count(outputs)
        expect(node.locator(".target")).to_have_count(inputs)
        expect(node.locator(".source")).to_have_count(outputs)

    def add_training_piece(self):
        self.click("添加拼图")
        self.click("训练模型")
        expect(self.node("fit2")).to_be_in_viewport()
        self.check_shape("fit2")
        expect(self.page.get_by_label("训练数据", exact=True)).to_have_value("")

    def test_shape_stays_fixed_while_pointing_and_dragging(self):
        page = self.page
        expect(self.node("report")).to_be_in_viewport()
        self.check_shape("source", inputs=0)
        for key in ("split", "prep", "fit", "report"):
            self.check_shape(key)
        fit = self.node("fit")
        expect(fit.locator(".source")).to_have_attribute("title", "拖到下游拼图，自动匹配输出")
        expect(fit.locator(".target")).to_have_attribute("title", "连接上游拼图")
        output = self.node("source").locator(".source")
        output.click()
        self.node("prep").click()
        self.check_shape("fit")
        output.hover()
        page.mouse.down()
        fit.locator(".target").hover()
        expect(page.locator(".react-flow__connection.valid")).to_have_count(1)
        self.check_shape("fit")
        page.mouse.move(420, 180, steps=8)
        page.mouse.up()
        self.check_shape("fit")
        expect(page.locator(".react-flow__edge")).to_have_count(4)

    def test_drag_prepared_features_to_second_model(self):
        self.add_training_piece()
        self.drag_port("prep", "fit2", center=True)
        self.check_shape("prep")
        self.check_shape("fit2")
        expect(self.page.locator(".react-flow__edge")).to_have_count(5)
        self.click("JSON")
        nodes = json.loads(self.page.get_by_label("工作流 JSON 草稿").input_value())["nodes"]
        for key in ("fit", "fit2"):
            self.assertEqual(nodes[key]["inputs"], {"data": "prep.prepared"})

    def test_four_evaluations_share_one_outlet(self):
        page = self.page
        for key in ("evaluate", "evaluate2", "evaluate3"):
            self.node("fit").click()
            self.click("添加拼图")
            self.click("评估模型")
            expect(self.node(key)).to_be_visible()
            expect(page.get_by_label("含实际值和预测值的表格", exact=True)).to_have_value("fit.predictions")

        paths = page.locator('.react-flow__edge[aria-label^="Edge from fit to "] .react-flow__edge-path')

        def check_branches(count):
            self.check_shape("fit")
            expect(paths).to_have_count(count)
            starts = paths.evaluate_all("""paths => paths.map(path => {
                const {x, y} = path.getPointAtLength(0)
                return [x, y]
            })""")
            self.assertEqual(starts, [starts[0]] * count)

        check_branches(4)
        page.keyboard.press("Delete")
        expect(self.node("evaluate3")).to_have_count(0)
        check_branches(3)
        self.click("撤销")
        expect(self.node("evaluate3")).to_be_visible()
        check_branches(4)

    def test_fill_training_then_validation_without_overwriting(self):
        self.add_training_piece()
        page = self.page
        training = page.get_by_label("训练数据", exact=True)
        validation = page.get_by_label("验证数据（可选）", exact=True)
        self.drag_port("source", "fit2", center=True)
        expect(training).to_have_value("source.output")
        expect(validation).to_have_value("")
        self.click("添加拼图")
        self.click("读取本地表格")
        self.drag_port("file", "fit2")
        self.node("fit2").click()
        expect(training).to_have_value("source.output")
        expect(validation).to_have_value("file.output")
        self.check_shape("fit2")
        expect(page.locator(".react-flow__edge")).to_have_count(6)

        # 数据入口都已占用，第三张表不能覆盖玩家先前接好的两条线。
        self.drag_port("fit", "fit2")
        expect(page.get_by_role("alert")).to_contain_text("已保留原有连线")
        expect(page.get_by_role("menuitem")).to_have_count(0)
        expect(training).to_have_value("source.output")
        expect(validation).to_have_value("file.output")
        expect(page.locator(".react-flow__edge")).to_have_count(6)

    def test_delete_only_selected_validation_wire(self):
        page = self.page
        expect(self.node("report")).to_be_in_viewport()
        self.click("添加拼图")
        self.click("读取本地表格")
        self.drag_port("file", "fit")
        self.check_shape("fit")
        self.node("fit").click()
        training = page.get_by_label("训练数据", exact=True)
        validation = page.get_by_label("验证数据（可选）", exact=True)
        expect(training).to_have_value("prep.prepared")
        expect(validation).to_have_value("file.output")
        wire = page.locator('.react-flow__edge[aria-label="Edge from file to fit"]')
        self.click_wire(wire.locator(".react-flow__edge-interaction"))
        expect(page.get_by_role("button", name="断开连线", exact=True)).to_be_visible()
        page.keyboard.press("Delete")
        expect(wire).to_have_count(0)
        expect(page.locator(".react-flow__edge")).to_have_count(4)
        self.node("fit").click()
        expect(training).to_have_value("prep.prepared")
        expect(validation).to_have_value("")
        self.click("撤销")
        expect(wire).to_have_count(1)

    def test_select_each_wire_between_the_same_pieces(self):
        page = self.page
        self.start_local_table()
        self.click("添加拼图")
        self.click("训练模型")
        expect(self.node("fit")).to_be_in_viewport()
        self.drag_port("file", "fit")
        self.drag_port("file", "fit")
        wires = page.locator('.react-flow__edge[aria-label="Edge from file to fit"] .react-flow__edge-interaction')
        expect(wires).to_have_count(2)
        self.check_shape("file", inputs=0)
        self.check_shape("fit")
        self.assertNotEqual(wires.first.get_attribute("d"), wires.last.get_attribute("d"))
        for index, remaining in enumerate(("other", "data")):
            self.click_wire(wires.nth(index))
            self.click("断开连线")
            expect(wires).to_have_count(1)
            inputs = page.evaluate("JSON.parse(localStorage.getItem('gml.canvas.sklearn')).nodes.fit.inputs")
            self.assertEqual(inputs, {remaining: "file"})
            page.keyboard.press("Control+z")
            expect(wires).to_have_count(2)

    def test_branch_both_slices_to_another_model_and_undo(self):
        self.add_training_piece()
        self.drag_port("split", "fit2")
        self.check_shape("split")
        self.check_shape("fit2")
        expect(self.page.locator(".react-flow__edge")).to_have_count(5)
        expect(self.page.get_by_label("训练数据", exact=True)).to_have_value("split.first")
        expect(self.page.get_by_label("验证数据（可选）", exact=True)).to_have_value("split.second")
        self.click("撤销")
        expect(self.page.locator(".react-flow__edge")).to_have_count(4)
        self.check_shape("fit2")

    def test_reconnect_both_slices_with_one_wire(self):
        page = self.page
        expect(self.node("report")).to_be_in_viewport()
        wires = page.locator(".react-flow__edge-interaction")
        expect(wires).to_have_count(4)
        self.click_wire(wires.nth(1))
        self.click("断开连线")
        expect(wires).to_have_count(3)
        self.check_shape("split")
        self.check_shape("prep")
        self.drag_port("split", "prep")
        expect(wires).to_have_count(4)
        self.node("prep").click()
        expect(page.get_by_label("学习规则的数据", exact=True)).to_have_value("split.first")
        expect(page.get_by_label("按相同规则处理的数据（可选）", exact=True)).to_have_value("split.second")
        self.click("JSON")
        graph = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())
        self.assertEqual(graph["nodes"]["prep"]["inputs"], {"data": "split.first", "other": "split.second"})
