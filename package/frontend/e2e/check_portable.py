"""从画布查看命名出口，确认导出的运行包可以独立复现结果。"""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from playwright.sync_api import expect

from check_run import ServiceCase


SAMPLE = """PIECE = {
    "id": "Sample", "version": 1, "label": "抽样",
    "inputs": {"data": {"type": "Table", "label": "数据表"}},
    "outputs": {
        "rows": {"type": "Table", "label": "样本"},
        "size": {"type": "Scalar", "label": "总行数"},
    },
}
def execute(data):
    return {"rows": data.head(5), "size": data.height}
"""


class PortableTests(ServiceCase):
    def setUp(self):
        self.pieces_directory = Path(self.enterContext(TemporaryDirectory()))
        for name in ("Sample", "Unused"):
            path = self.pieces_directory / f"{name}.py"
            path.write_text(SAMPLE.replace("Sample", name), encoding="utf-8")
        super().setUp()

    def test_run_review_and_export_custom_piece(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.Sklearn@1"},
                "sample": {"type": "custom.Sample@1", "inputs": {"data": "raw"}},
                "view": {
                    "type": "table.FirstRows@1",
                    "inputs": {"data": "sample.rows"},
                },
            },
        }
        self.click("JSON")
        draft = self.page.get_by_label("工作流 JSON 草稿")
        draft.fill(json.dumps(graph))
        draft.press("Control+Enter")
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_be_visible(timeout=60_000)
        picker.select_option("sample.rows")
        expect(self.result).to_contain_text("1–5 / 5 行")
        picker.select_option("sample.size")
        expect(self.result.get_by_text("150", exact=True)).to_be_visible()

        messages = []
        requests = []

        def confirm(dialog):
            messages.append(dialog.message)
            if len(messages) == 1:
                dialog.dismiss()
            else:
                dialog.accept()

        self.page.on("dialog", confirm)
        self.page.on("request", lambda req: requests.append(req.url.split("/")[-1]))
        self.export_bundle()
        self.assertEqual(len(messages), 1)
        self.assertIn("自定义拼图源码", messages[0])
        self.assertNotIn("bundle", requests)
        with self.page.expect_download(timeout=60_000) as saved:
            self.export_bundle()
        self.assertEqual(len(messages), 2)
        self.assertEqual(requests.count("bundle"), 1)

        folder = self.root / "解压目录"
        with ZipFile(saved.value.path()) as archive:
            pieces = [p for p in archive.namelist() if p.startswith("pieces/")]
            self.assertEqual([archive.read(p).decode() for p in pieces], [SAMPLE])
            archive.extractall(folder)

        # 子进程只从解压目录加载运行代码和拼图。
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"PYTHONPATH", "GML_PIECES_DIR"}
        }
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "run.py"],
            cwd=folder,
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"raw\s+150 行")
        self.assertRegex(result.stdout, r"view\s+5 行")
