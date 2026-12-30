"""构建画布后，运行 python package/frontend/e2e/check_workflow.py 验证两种数据入口。"""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from playwright.sync_api import expect

from check_canvas import CanvasCase

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from package.runtime.engine import run
from package.shared.protocol.workflow import decode


class WorkflowTests(CanvasCase):
    def setUp(self):
        super().setUp()
        self.draft = self.page.get_by_label("工作流 JSON 草稿")

    def export(self):
        self.click("JSON")
        with self.page.expect_download() as download:
            self.click("导出 JSON")
        return decode(download.value.path().read_bytes())

    def test_sklearn(self):
        page = self.page
        self.node("source").click()
        page.get_by_label("数据集", exact=True).select_option("load_wine")
        self.click("JSON")
        original = self.draft.input_value()
        graph = decode(original)
        self.assertEqual(graph["nodes"]["source"]["params"]["dataset"], "load_wine")

        self.draft.fill("{")
        self.draft.press("Control+Enter")
        expect(page.get_by_role("alert")).to_be_visible()
        expect(self.draft).to_have_value("{")
        page.once("dialog", lambda dialog: dialog.accept())
        self.click("恢复画布内容")
        expect(self.draft).to_have_value(original)

        graph["nodes"]["split"]["params"]["test_size"] = 0.25
        text = json.dumps(graph, ensure_ascii=False)
        page.locator('input[type="file"][accept=".json"]').set_input_files(
            {
                "name": "样本.json",
                "mimeType": "application/json",
                "buffer": text.encode(),
            }
        )
        expect(self.draft).to_have_value(text)
        self.click("应用到画布")
        expect(self.draft).not_to_be_visible()
        page.reload()

        saved = self.export()
        self.assertEqual(saved, graph)
        self.assertEqual(run(saved, target="fit.predictions").height, 45)
        self.assertIn("accuracy", run(saved, target="report").metrics)

    def test_scaling_method_roundtrip(self):
        page = self.page
        self.node("prep").click()
        method = page.get_by_role("combobox", name="标准化方法", exact=True)
        expect(method.locator("option")).to_have_text(
            ["Z-score", "Min-Max（0 至 1）", "无", "自定义"]
        )
        expect(method).to_have_value("zscore")
        expect(page.get_by_role("checkbox", name="标准化数值")).to_have_count(0)
        expect(page.get_by_role("checkbox", name="缩放数值到 0 至 1")).to_have_count(0)

        self.click("JSON")
        graph = decode(self.draft.input_value())
        graph["nodes"]["prep"]["params"] = {
            "numeric": "mean", "standardize": True, "minmax": True,
        }
        self.draft.fill(json.dumps(graph))
        self.click("应用到画布")
        self.node("prep").click()
        expect(method).to_have_value("minmax")

        method.select_option("custom")
        formula = page.get_by_label("标准化公式", exact=True)
        expect(formula).to_have_value("(x - mean) / std")
        formula.fill("(x - min) / (max - min)")
        formula.blur()
        self.click("JSON")
        graph = decode(self.draft.input_value())
        self.assertEqual(
            graph["nodes"]["prep"]["params"]["formula"], "(x - min) / (max - min)"
        )
        self.click("应用到画布")
        self.node("prep").click()
        expect(method).to_have_value("custom")
        expect(formula).to_have_value("(x - min) / (max - min)")

        for choice, standardize, minmax in (
            ("none", False, False),
            ("zscore", True, False),
            ("minmax", False, True),
        ):
            with self.subTest(choice=choice):
                method.select_option(choice)
                expect(formula).to_have_count(0)
                self.click("JSON")
                params = decode(self.draft.input_value())["nodes"]["prep"]["params"]
                self.assertEqual(
                    params,
                    {"numeric": "mean", "standardize": standardize, "minmax": minmax},
                )
                self.click("应用到画布")
                self.node("prep").click()
                expect(method).to_have_value(choice)

    def test_local(self):
        self.page.get_by_label("工作流起点").select_option("local")
        self.node("source").click()
        field = self.page.get_by_label("数据文件", exact=True)
        field.fill("样本.csv")
        field.blur()
        saved = self.export()
        with TemporaryDirectory() as folder:
            (Path(folder) / "样本.csv").write_text("分数\n10\n30\n", encoding="utf-8")
            self.assertEqual(list(saved["nodes"]), ["source"])
            self.assertEqual(run(saved, target="source", directory=folder).rows(), [(10,), (30,)])


if __name__ == "__main__":
    unittest.main()
