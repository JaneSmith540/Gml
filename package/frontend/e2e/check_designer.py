"""检查自定义拼图从编辑、下载到按版本运行的完整流程。"""

from playwright.sync_api import expect

from check_run import ServiceCase
from package.nodes.custom import load_pieces, use_pieces
from package.runtime.engine import WorkflowSession


class DesignerTests(ServiceCase):
    def setUp(self):
        super().setUp()
        self.click("添加拼图")
        self.click("自定义拼图")
        self.modal = self.page.get_by_role("dialog", name="自定义拼图")
        self.preview = self.modal.get_by_label("拼图源码")

    def download(self):
        with self.page.expect_download() as pending:
            self.click("下载 .py")
        file = pending.value
        path = self.root / file.suggested_filename
        file.save_as(path)
        self.assertEqual(path.read_text("utf-8"), self.preview.text_content())
        return path

    def test_edit_and_run_both_versions(self):
        first = self.download()
        with self.page.expect_file_chooser() as chooser:
            self.click("打开 .py")
        chooser.value.set_files(first)
        version = self.modal.get_by_label("版本号")
        expect(version).to_have_value("2")
        version.fill("1")
        expect(self.modal.get_by_role("button", name="下载 .py")).to_be_disabled()
        version.fill("2")
        self.modal.get_by_label("参数 1 默认值").fill("10")
        self.click("添加输出")
        self.modal.get_by_label("输出 1 变量名").fill("table")
        self.modal.get_by_label("输出 2 变量名").fill("ids")
        self.modal.get_by_label("输出 2 类型").fill("RowIds")
        self.modal.get_by_label("Python 函数体").fill(
            'table = data.with_row_index("行号", offset=start)\n'
            'return {"table": table, "ids": table["行号"].to_list()}'
        )
        expect(self.preview).to_contain_text('"type": "RowIds"')
        self.assertNotEqual(self.download(), first)
        self.page.keyboard.press("Escape")
        expect(self.modal).not_to_be_visible()

        (self.root / "样本.csv").write_text("分数\n8\n9\n", encoding="utf-8")
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
                "one": {"type": "custom.AddRowIndex@1", "inputs": {"data": "raw"}},
                "two": {"type": "custom.AddRowIndex@2", "inputs": {"data": "raw"}},
            },
        }
        with use_pieces(load_pieces(self.root)):
            session = WorkflowSession(directory=self.root)
            self.assertEqual(session.run(graph, target="one").rows(), [(1, 8), (2, 9)])
            self.assertEqual(session.run(graph, target="two.ids"), [10, 11])

    def test_reject_unknown_file_and_duplicate_argument(self):
        before = self.preview.text_content()
        with self.page.expect_file_chooser() as chooser:
            self.click("打开 .py")
        chooser.value.set_files(
            {
                "name": "other.py",
                "mimeType": "text/x-python",
                "buffer": b"print(123)\n",
            }
        )
        expect(self.modal.get_by_role("alert")).to_contain_text("草稿已保留")
        self.assertEqual(self.preview.text_content(), before)
        self.click("添加输入")
        self.modal.get_by_label("输入 2 变量名").fill("start")
        expect(self.modal.get_by_role("button", name="下载 .py")).to_be_disabled()
        self.click("删除输入 2")
        expect(self.modal.get_by_role("button", name="下载 .py")).to_be_enabled()
