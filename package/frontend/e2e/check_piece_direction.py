"""拖动、恢复和封装拼图时，输入和输出始终留在各自的一侧。"""

import re

from playwright.sync_api import expect

from check_canvas import CanvasCase


class PieceDirectionTests(CanvasCase):
    def check_ports(self, key):
        piece = self.node(key)
        expect(piece.locator(".outline")).to_have_css("transform", "none")
        for kind, side in (("target", "left"), ("source", "right")):
            ports = piece.locator("." + kind)
            expect(ports.first).to_be_visible()
            for port in ports.all():
                expect(port).to_have_attribute("data-handlepos", side)
                # 也检查实际点击区域，避免接线位置和拼图轮廓不一致。
                box = piece.bounding_box()
                handle = port.bounding_box()
                x = handle["x"] + handle["width"] / 2
                edge = box["x"] if side == "left" else box["x"] + box["width"]
                self.assertLess(abs(x - edge), box["width"] * 0.12)

    def test_drag_evaluation_to_left_and_reload(self):
        page = self.page
        fit, report = self.node("fit"), self.node("report")
        expect(report).to_be_in_viewport(ratio=0.9)
        self.check_ports("fit")
        self.check_ports("report")
        start = report.bounding_box()
        destination = self.node("split").bounding_box()
        page.mouse.move(
            start["x"] + start["width"] / 2, start["y"] + start["height"] / 2
        )
        page.mouse.down()
        page.mouse.move(destination["x"], destination["y"] + 140, steps=15)
        page.mouse.up()
        expect(page.get_by_role("button", name="撤销", exact=True)).to_be_enabled()
        for reload in (False, True):
            if reload:
                page.reload()
            expect(page.locator(".react-flow__edge-path")).to_have_count(5)
            self.assertLess(report.bounding_box()["x"], fit.bounding_box()["x"])
            self.check_ports("fit")
            self.check_ports("report")
            report.click()
            expect(
                page.get_by_label("含实际值和预测值的表格", exact=True)
            ).to_have_value("fit.predictions")

    def test_returning_wire_and_group(self):
        page = self.page
        # 还原双行布局，第二行的训练和评估拼图近乎等高。
        expect(self.node("report")).to_be_in_viewport(ratio=0.9)
        page.evaluate("""() => {
            const key = 'gml.canvas.sklearn'
            const graph = JSON.parse(localStorage.getItem(key))
            graph.layout.fit = {x: 460, y: 215}
            graph.layout.report = {x: 0, y: 225}
            localStorage.setItem(key, JSON.stringify(graph))
        }""")
        page.reload()
        edges = page.locator(".react-flow__edge-path")
        expect(edges).to_have_count(5)
        fit, report = self.node("fit"), self.node("report")
        self.check_ports("fit")
        self.check_ports("report")
        # 按实际 SVG 路径检查箭头、出入口和绕行位置，再从中段断开并重新接线。
        path = edges.last
        expect(path).to_have_attribute("marker-end", re.compile("url"))
        start, middle, end = path.evaluate("""p => [0, .5, 1].map(t => {
            const point = p.getPointAtLength(t * p.getTotalLength()).matrixTransform(p.getScreenCTM())
            return { x: point.x, y: point.y }
        })""")
        a, b = fit.bounding_box(), report.bounding_box()
        self.assertGreater(start["x"], a["x"] + a["width"] * 0.9)
        self.assertLess(end["x"], b["x"] + b["width"] * 0.1)
        self.assertGreater(middle["y"], max(r["y"] + r["height"] for r in (a, b)))
        page.mouse.click(middle["x"], middle["y"])
        self.click("断开 fit → report")
        expect(edges).to_have_count(4)
        fit.get_by_title("预测表", exact=True).drag_to(report.locator(".target"))
        expect(edges).to_have_count(5)
        report.click()
        expect(page.get_by_label("含实际值和预测值的表格", exact=True)).to_have_value(
            "fit.predictions"
        )
        fit.click(modifiers=["Control"])
        self.click("封装为组合拼图")
        self.check_ports("group")
        self.node("group").dblclick()
        self.check_ports("fit")
        self.check_ports("report")
