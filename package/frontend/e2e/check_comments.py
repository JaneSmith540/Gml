"""在画布中应用 Python 注释，刷新并改参数后检查生成的脚本。"""

import re
import unittest

from playwright.sync_api import expect

from check_run import ServiceCase


class CommentTests(ServiceCase):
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
