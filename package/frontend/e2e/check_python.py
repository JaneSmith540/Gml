"""验证 Python 草稿和画布之间的编辑、文件交换与错误处理。"""

import ast
import re
import unittest

from playwright.sync_api import expect

from check_run import ServiceCase


class PythonTests(ServiceCase):
    use_directory = True

    def expect_source_summary(self, summary):
        head = self.node("source").locator(".piece-head")
        expect(head).to_have_attribute("title", re.compile(r"\n" + re.escape(summary) + "$"))

    def open_editor(self, expected):
        self.click("Python")
        draft = self.page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(re.compile(re.escape(expected)), timeout=30_000)
        return draft

    def test_edit_run_and_undo(self):
        draft = self.open_editor("load_iris")
        draft.fill(draft.input_value().replace("load_iris", "load_wine"))
        draft.press("Control+Enter")
        self.expect_source_summary("load_wine()")
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 178 行", timeout=60_000)
        self.click("撤销")
        self.expect_source_summary("load_iris()")
        expect(self.result).not_to_be_visible()

    def test_import_apply_and_export(self):
        self.page.get_by_label("工作流起点").select_option("local")
        (self.root / "样本.csv").write_text("分数\n186\n", encoding="utf-8")
        source = "from package.runtime import steps as ml\n\nsource = ml.read_table(file='样本.csv')\n"
        draft = self.open_editor("ml.read_table")
        with self.page.expect_file_chooser() as selected:
            self.click("导入 Python")
        selected.value.set_files(
            {"name": "读取.py", "mimeType": "text/x-python", "buffer": source.encode()}
        )
        expect(draft).to_have_value(source)
        self.click("应用到画布")
        self.expect_source_summary("样本.csv")
        expect(self.node("profile")).to_have_count(0)
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="186", exact=True)).to_be_visible(
            timeout=60_000
        )
        self.open_editor("样本.csv")
        with self.page.expect_download() as saved:
            self.click("导出 Python")
        self.assertEqual(saved.value.suggested_filename, "workflow.py")
        exported = saved.value.path().read_text(encoding="utf-8-sig")
        self.assertEqual(ast.dump(ast.parse(exported)), ast.dump(ast.parse(source)))

    def test_invalid_draft_is_not_executed(self):
        draft = self.open_editor("load_iris")
        marker = self.root / "不应生成.txt"
        text = f"from package.runtime import steps as ml\n\nopen({str(marker)!r}, 'w').close()"
        draft.fill(text)
        self.click("应用到画布")
        expect(self.page.get_by_role("alert")).to_contain_text(
            re.compile(r"第\s*3\s*行")
        )
        expect(draft).to_have_value(text)
        self.assertFalse(marker.exists())
        self.page.once("dialog", lambda dialog: dialog.accept())
        self.click("关闭 Python 编辑器")
        self.expect_source_summary("load_iris()")


if __name__ == "__main__":
    unittest.main()
