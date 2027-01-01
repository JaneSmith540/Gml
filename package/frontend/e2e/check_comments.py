"""验证便条的画布交互以及与 Python 注释的双向转换。"""

import re
import unittest

from playwright.sync_api import expect

from check_run import ServiceCase


class CommentTests(ServiceCase):
    def test_note_expands_in_place_and_restores_scroll(self):
        page = self.page
        prep = self.node("prep")
        prep.click(button="right")
        page.get_by_role("menuitem", name="添加便条").click()
        note = page.get_by_label("便条正文")
        expect(note).to_be_focused()
        text = "\n".join(f"第 {i} 折只使用训练集统计量。" for i in range(30))
        note.fill(text)
        self.click("完成")
        toggle = page.locator(".note-toggle")
        expect(toggle).to_have_text("展开")
        expect(note).to_have_js_property("scrollTop", 0)
        before = prep.bounding_box(), toggle.bounding_box()
        wires = page.locator(".react-flow__edge-path")
        expect(wires).to_have_count(5)
        paths = wires.evaluate_all("items => items.map(path => path.getAttribute('d'))")
        toggle.click()
        expect(toggle).to_have_text("收起")
        page.wait_for_function("() => document.querySelector('.piece-note textarea').clientHeight > 69")
        self.assertEqual(before, (prep.bounding_box(), toggle.bounding_box()))
        self.assertEqual(paths, wires.evaluate_all("items => items.map(path => path.getAttribute('d'))"))
        note.evaluate("el => el.scrollTop = 120")
        toggle.click()
        expect(note).to_have_js_property("scrollTop", 0)
        toggle.click()
        expect(note).to_have_js_property("scrollTop", 120)
        self.click("折叠便条")
        page.reload()
        prep.locator(".note-pin").click()
        expect(note).to_have_value(text)
        self.click("编辑")
        note.press("Control+a")
        note.press("Delete")
        note.press("Escape")
        expect(note).to_have_value(text)
        expect(prep).to_be_visible()
        self.click("删除便条")
        expect(note).not_to_be_visible()
        self.click("撤销")
        prep.locator(".note-pin").click()
        expect(note).to_have_value(text)
        self.click("重做")
        expect(note).not_to_be_visible()
        expect(prep.locator(".note-pin")).to_have_count(0)

    def test_note_preserves_python_comments_and_copies_with_piece(self):
        self.click("Python")
        draft = self.page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(re.compile("load_iris"), timeout=30_000)
        script = draft.input_value()
        line = next(line for line in script.splitlines() if line.startswith("source ="))
        draft.fill(script.replace(line, "#原注释\n" + line + "  # 行尾"))
        draft.press("Control+Enter")
        self.node("source").locator(".note-pin").click()
        note = self.page.get_by_label("便条正文")
        expect(note).to_have_value("原注释")
        self.click("编辑")
        note.fill("原注释\n补充说明")
        note.press("Control+Enter")
        self.click("Python")
        expect(draft).to_have_value(re.compile(r"#原注释\n# 补充说明\nsource = .*# 行尾"), timeout=30_000)
        draft.press("Control+Enter")
        self.node("source").click(button="right")
        self.page.get_by_role("menuitem", name="创建副本").click()
        self.node("source2").locator(".note-pin").click()
        expect(note).to_have_value("原注释\n补充说明")
        self.click("删除便条")
        self.click("Python")
        expect(draft).to_have_value(re.compile(r"source2 = .*# 行尾"), timeout=30_000)
        self.assertEqual(draft.input_value().count("# 补充说明"), 1)

    def test_comments_after_reload_and_edit(self):
        self.click("Python")
        draft = self.page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(re.compile("load_iris"), timeout=30_000)
        text = draft.input_value().replace("source =", "# 数据集\nsource =")
        draft.fill("# 训练\n" + text + "# 完成\n")
        draft.press("Control+Enter")
        expect(draft).not_to_be_visible()
        self.page.reload()
        self.node("source").click()
        self.page.get_by_label("数据集", exact=True).select_option("load_wine")
        self.click("Python")
        expect(draft).to_have_value(re.compile("load_wine"), timeout=30_000)
        text = draft.input_value()
        self.assertTrue(text.startswith("# 训练\n"))
        self.assertIn("# 数据集\nsource =", text)
        self.assertTrue(text.endswith("# 完成\n"))


if __name__ == "__main__":
    unittest.main()
