"""通过本机服务导出画布，检查下载内容和缺少接线时的提示。"""

import json
import re
import unittest
from zipfile import ZipFile

from playwright.sync_api import expect

from check_run import ServiceCase


class BundleTests(ServiceCase):
    use_directory = True

    def setUp(self):
        super().setUp()
        self.export = self.page.get_by_role("button", name="导出", exact=True)

    def test_download_applied_graph_with_comments(self):
        (self.root / "样本.csv").write_text("x\n1\n", encoding="utf-8")
        graph = {
            "schemaVersion": 1,
            "comments": {"before": ["# 本地样本"]},
            "nodes": {
                "raw": {
                    "type": "dataset.File@1",
                    "name": "读取样本" * 10,
                    "params": {"file": "样本.csv"},
                    "comments": {"inline": "# 输入数据"},
                }
            },
        }
        self.click("JSON")
        draft = self.page.get_by_label("工作流 JSON 草稿")
        draft.fill(json.dumps(graph, ensure_ascii=False))
        expect(self.export).to_be_disabled()
        draft.press("Control+Enter")
        expect(self.export).to_be_enabled()
        for width in (980, 390):
            self.page.set_viewport_size({"width": width, "height": 820})
            expect(self.export).to_be_in_viewport()
            self.assertTrue(
                self.page.locator(".header").evaluate(
                    "bar => bar.scrollWidth <= bar.clientWidth"
                )
            )
        with self.page.expect_download(timeout=60_000) as saved:
            self.export_bundle()
        self.assertEqual(saved.value.suggested_filename, "gml-workflow.zip")
        with ZipFile(saved.value.path()) as archive:
            names = archive.namelist()
            self.assertIn("run.py", names)
            self.assertIn("requirements.txt", names)
            self.assertFalse(any(name.endswith((".csv", ".pkl")) for name in names))
            self.assertEqual(json.loads(archive.read("workflow.gml.json")), graph)
            script = archive.read("workflow.py").decode()
            self.assertTrue(script.startswith("# 本地样本\n"))
            self.assertIn("  # 输入数据", script)

    def test_missing_input_keeps_canvas_editable(self):
        self.clear_canvas()
        self.export.click()
        expect(self.page.get_by_role("menuitem", name="运行包（ZIP）")).to_be_disabled()
        self.page.keyboard.press("Escape")
        self.click("Python")
        draft = self.page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(re.compile("import steps as ml"), timeout=30_000)
        draft.fill(draft.input_value() + "head = ml.first_rows()\n")
        expect(self.export).to_be_disabled()
        draft.press("Control+Enter")
        self.export_bundle()
        alert = self.page.get_by_role("alert")
        expect(alert).to_contain_text("拼图 head", timeout=30_000)
        expect(alert).to_contain_text("请连接上游拼图")
        expect(self.export).to_be_enabled()
        expect(self.node("head")).to_be_visible()


if __name__ == "__main__":
    unittest.main()
