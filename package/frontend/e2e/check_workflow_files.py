"""验证顶栏的工作流导入、分享和撤销。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_run import ServiceCase


def open_file(case, file):
    with case.page.expect_file_chooser() as chooser:
        case.click("导入工作流")
    chooser.value.set_files(file)


def workflow_file(graph):
    return {
        "name": "示例.gml.json",
        "mimeType": "application/json",
        "buffer": json.dumps(graph, ensure_ascii=False).encode("utf-8-sig"),
    }


class WorkflowFileTests(CanvasCase):
    def test_download_and_reopen_after_clearing_canvas(self):
        page = self.page
        expect(page.get_by_label("工作流起点")).to_have_count(0)
        self.node("prep").click(button="right")
        page.get_by_role("menuitem", name="添加便条").click()
        page.get_by_label("便条正文").fill("仅使用训练集的均值")
        self.click("完成")
        self.click("导出")
        items = page.get_by_role("menuitem")
        expect(items).to_have_count(2)
        expect(items.first).to_have_accessible_name("运行包（ZIP）")
        expect(items.last).to_have_accessible_name("工作流（JSON）")
        expect(items.first).to_be_disabled()
        expect(items.last).to_be_focused()
        with page.expect_download() as saved:
            page.keyboard.press("Enter")
        self.assertEqual(saved.value.suggested_filename, "workflow.gml.json")
        expected = json.loads(saved.value.path().read_bytes())
        self.assertEqual(expected["nodes"]["prep"]["comments"]["before"], ["# 仅使用训练集的均值"])
        self.clear_canvas()
        page.reload()
        expect(page.get_by_role("button", name="添加第一块拼图")).to_be_visible()
        open_file(self, {
            "name": saved.value.suggested_filename,
            "mimeType": "application/json",
            "buffer": saved.value.path().read_bytes(),
        })
        expect(page.locator(".react-flow__edge")).to_have_count(5)
        page.reload()
        expect(self.node("prep").locator(".note-pin")).to_be_visible()
        self.click("JSON")
        self.assertEqual(json.loads(page.get_by_label("工作流 JSON 草稿").input_value()), expected)

    def test_invalid_or_cancelled_import_leaves_canvas_untouched(self):
        page = self.page
        expect(self.node("source")).to_be_visible()
        for data, message in [
            (b"\xff", "UTF-8"),
            (b'{"schemaVersion":1,"nodes":{},"nodes":{}}', "重复填写"),
            (b'{"schemaVersion":1,"nodes":{"a":{"type":"unknown"}}}', "不在拼图库"),
        ]:
            open_file(self, {"name": "异常.json", "mimeType": "application/json", "buffer": data})
            expect(page.get_by_role("alert")).to_contain_text(message)
            self.click("关闭提示")
        page.once("dialog", lambda dialog: dialog.dismiss())
        with page.expect_event("dialog") as confirm:
            open_file(self, workflow_file({"schemaVersion": 1, "nodes": {}}))
        self.assertIn("替换整个工作流", confirm.value.message)
        expect(page.locator(".react-flow__node")).to_have_count(5)
        expect(page.get_by_role("button", name="撤销", exact=True)).to_be_disabled()

    def test_import_reframes_and_undo_returns_to_subcanvas(self):
        page = self.page
        self.clear_canvas()
        self.click("添加第一块拼图")
        self.click("组合拼图")
        self.node("group").dblclick()
        self.click("添加第一块拼图")
        self.click("读取本地表格")
        path = page.get_by_label("画布路径")
        expect(path).to_be_visible()
        graph = {
            "schemaVersion": 1,
            "nodes": {"source": {"type": "dataset.Sklearn@1"}},
            "layout": {"source": {"x": 12000, "y": -3000}},
            "groups": {"group": {"name": "新组合", "x": 12200, "y": -3000, "members": []}},
        }
        page.once("dialog", lambda dialog: dialog.accept())
        open_file(self, workflow_file(graph))
        expect(path).not_to_be_visible()
        expect(self.node("source")).to_be_in_viewport()
        expect(self.node("group")).to_contain_text("新组合")
        self.click("撤销")
        expect(path).to_be_visible()
        expect(self.node("file")).to_be_in_viewport()
        self.click("重做")
        expect(self.node("source")).to_be_in_viewport()


class RunSharedWorkflowTests(ServiceCase):
    def test_run_only_after_explicit_request(self):
        page = self.page
        graph = {
            "schemaVersion": 1,
            "nodes": {"wine": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_wine"}}},
        }
        requests = []
        page.on("request", lambda req: requests.append(req.url.split("/")[-1]))
        page.once("dialog", lambda dialog: dialog.accept())
        open_file(self, workflow_file(graph))
        expect(self.node("wine")).to_be_in_viewport()
        expect(page.locator(".piece.active")).to_have_count(0)
        self.assertFalse({"run", "run-all", "column-hints"}.intersection(requests))
        self.click("全部运行")
        expect(self.result).to_contain_text("178 行", timeout=60_000)
