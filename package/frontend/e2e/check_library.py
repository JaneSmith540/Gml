"""从服务启动时指定的目录加载声明，实际运行使用同一份代码。"""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from playwright.sync_api import expect

from check_run import ServiceCase


class LibraryTests(ServiceCase):
    def setUp(self):
        self.pieces_directory = Path(self.enterContext(TemporaryDirectory()))
        self.file = self.pieces_directory / "sample.py"
        self.file.write_text(
            """PIECE = {
    "id": "Sample",
    "version": 3,
    "label": "抽取样本",
    "description": "保留开头几行 <示例>",
    "inputs": {"data": {"label": "对象", "type": "SampleData"}},
    "outputs": {"rows": {"label": "抽样结果", "type": "Table"}},
    "params": {"count": {"kind": "int", "label": "取几行", "default": 2}},
}
def execute(data, count):
    return {"rows": data.head(count)}
""",
            encoding="utf-8",
        )
        super().setUp()

    def test_load_and_run_snapshot(self):
        self.assertNotIn("data.head(count)", self.page.content())
        self.file.unlink()
        self.click("添加拼图")
        self.page.get_by_role("button", name=re.compile("抽取样本 · v3")).click()
        info = self.page.get_by_role("button", name="拼图说明")
        expect(info).to_have_attribute("title", re.compile("保留开头几行 <示例>"))
        info.click()
        expect(self.page.locator("#piece-help")).to_contain_text("保留开头几行 <示例>")
        self.page.keyboard.press("Escape")
        if not self.page.get_by_label("对象", exact=True).is_visible():
            self.page.locator(".incoming > summary").click()
        self.page.get_by_label("对象", exact=True).select_option("source.output")
        expect(
            self.page.get_by_text(re.compile("上游声明为 Table.*仍可运行"))
        ).to_be_visible()
        field = self.page.get_by_label("取几行", exact=True)
        field.fill("4")
        field.blur()
        self.page.get_by_label("运行目标").select_option("sample.rows")
        self.click("运行至此")
        expect(self.result).to_contain_text("1–4 / 4 行", timeout=60_000)
        self.click("Python")
        draft = self.page.get_by_label("工作流 Python 草稿")
        expect(draft).to_have_value(
            re.compile(r"ml\.custom\('custom\.Sample@3', data=source, count=4\)")
        )
        draft.press("Control+Enter")
        self.page.reload()
        expect(self.node("sample")).to_contain_text("抽取样本")


class ComponentPortTests(ServiceCase):
    def setUp(self):
        self.pieces_directory = Path(self.enterContext(TemporaryDirectory()))
        loss = {"kind": "Model", "role": "loss", "state": "definition"}
        optimizer = {**loss, "role": "optimizer"}
        for name, fields in (
            (
                "组件",
                {
                    "id": "Parts",
                    "outputs": {
                        "adam": {"label": "优化器", "type": optimizer},
                        "entropy": {"label": "交叉熵", "type": loss},
                    },
                },
            ),
            (
                "选择损失函数",
                {
                    "id": "Choose",
                    "inputs": {"loss": {"label": "损失函数", "type": loss}},
                    "outputs": {"output": {"label": "选中的损失函数", "type": loss}},
                },
            ),
        ):
            spec = {"label": name, "version": 1, **fields}
            (self.pieces_directory / f"{name}.py").write_text(
                f"PIECE = {spec!r}\ndef execute(**inputs): raise RuntimeError()",
                encoding="utf-8",
            )
        super().setUp()

    def test_distinguish_model_roles_without_executing_the_piece(self):
        for name in ("组件", "选择损失函数"):
            self.click("添加拼图")
            self.page.get_by_role("button", name=re.compile(name + " · v1")).click()
        port = self.page.get_by_label("损失函数", exact=True)
        if not port.is_visible():
            self.page.locator(".incoming > summary").click()
        port.select_option("parts.adam")
        warning = self.page.locator(".incoming .warning")
        expect(warning).to_contain_text(re.compile("优化器.*损失函数.*仍可运行"))
        port.select_option("parts.entropy")
        expect(warning).to_have_count(0)
