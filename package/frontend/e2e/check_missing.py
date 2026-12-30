"""在千行表中查看缺失与填补明细，跳转不重跑工作流。"""

import csv
import json

import polars as pl
from playwright.sync_api import expect

from check_run import ServiceCase


class MissingTests(ServiceCase):
    use_directory = True

    def test_locate_missing_and_check_fills(self):
        # CSV 读取时会把 NaN 标记转换为空值。Parquet 可以保留两种缺失类型。
        scores = [float(60 + i % 41) for i in range(1, 1001)]
        scores[982], scores[996] = None, float("nan")
        pl.DataFrame({"编号": range(1, 1001), "数学": scores}).write_parquet(
            self.root / "成绩.parquet"
        )
        page = self.page
        calls = []
        page.on("request", lambda request: calls.append(request.url.split("/")[-1]))
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {
                    "type": "dataset.File@1",
                    "params": {"file": "成绩.parquet"},
                },
                "prep": {
                    "type": "table.Prepare@1",
                    "inputs": {"data": "source"},
                    "params": {"exclude": "编号"},
                },
            },
        }
        self.click("JSON")
        draft = page.get_by_label("工作流 JSON 草稿")
        draft.fill(json.dumps(graph, ensure_ascii=False))
        draft.press("Control+Enter")
        self.node("source").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 1000 行", timeout=60000)
        self.click("缺失明细 · 2")
        expect(self.result.locator("tbody th")).to_have_text(["983", "997"])
        expect(self.result.locator("td[data-null=true]")).to_have_text(["空值", "NaN"])
        with page.expect_download() as download:
            self.click("下载 CSV")
        with download.value.path().open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1000)
        self.result.get_by_role("button", name="看上下文").first.click()
        expect(self.result).to_contain_text("976–1000 / 1000 行")
        cell = self.result.locator("tr[data-located=true] td[data-column=true]")
        expect(cell).to_have_text("空值")
        expect(cell).to_be_in_viewport()
        self.result.get_by_label("表内行号").fill("1")
        self.click("定位")
        expect(self.result.locator("tr[data-located=true] th")).to_have_text("1")
        self.node("prep").click()
        self.click("运行至此")
        self.click("填补记录 · 2")
        expect(self.result.get_by_role("table", name="填补记录")).to_be_visible(
            timeout=60000
        )
        expect(self.result.locator(".fill-value")).to_have_text(["80", "80"])
        self.result.get_by_role("button", name="看上下文").last.click()
        expect(self.result.locator("tr[data-located=true] th")).to_have_text("997")
        self.assertEqual(calls.count("run"), 2)

    def test_return_to_missing_page_after_viewing_context(self):
        self.root.joinpath("样本.csv").write_text(
            "编号,成绩\n" + "".join(f"{i},\n" for i in range(1, 31)),
            encoding="utf-8",
        )
        self.page.get_by_label("工作流起点").select_option("local")
        source = self.page.get_by_label("数据文件", exact=True)
        source.fill("样本.csv")
        source.blur()
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 30 行", timeout=60000)
        self.click("缺失明细 · 30")
        self.click("下一页")
        expect(self.result).to_contain_text("26–30 / 30 项")
        self.result.get_by_role("button", name="看上下文").last.click()
        expect(self.result.locator("tr[data-located=true] th")).to_have_text("30")
        self.click("缺失明细 · 30")
        expect(self.result).to_contain_text("26–30 / 30 项")
