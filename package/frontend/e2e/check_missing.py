"""在千行表中查看缺失与填补明细，跳转不重跑工作流。"""

import csv
import json

import polars as pl
from playwright.sync_api import expect

from check_run import ServiceCase


class MissingTests(ServiceCase):
    use_directory = True

    def test_missing_training_features_show_how_to_recover(self):
        self.root.joinpath("商品.csv").write_text(
            "价格,库存,target\n1,2,0\n,3,1\n4,,0\n,2,1\n5,1,0\n6,2,1\n",
            encoding="utf-8",
        )
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {"type": "dataset.File@1", "params": {"file": "商品.csv"}},
                "prep": {
                    "type": "table.Prepare@1",
                    "inputs": {"data": "source"},
                    "params": {"numeric": "keep"},
                },
                "fit": {
                    "type": "table.Fit@1",
                    "name": "商品分类",
                    "inputs": {"data": "prep.prepared"},
                    "params": {"algorithm": "linear"},
                },
            },
        }
        self.click("JSON")
        draft = self.page.get_by_label("工作流 JSON 草稿")
        draft.fill(json.dumps(graph, ensure_ascii=False))
        draft.press("Control+Enter")
        self.click("全部运行")
        alert = self.page.get_by_role("alert")
        expect(alert).to_contain_text("商品分类", timeout=60_000)
        expect(alert).to_contain_text("LogisticRegression")
        expect(alert).to_contain_text("价格 缺失 2 个")
        expect(alert).to_contain_text("库存 缺失 1 个")
        expect(alert).not_to_contain_text("Traceback")
        self.click("去处理特征")
        expect(alert).to_be_hidden()
        self.page.get_by_label("数值列填补", exact=True).select_option("median")
        self.click("全部运行")
        expect(self.result.get_by_text("模型概览", exact=True)).to_be_visible(
            timeout=60_000
        )

    def test_custom_overview_export_and_reuse(self):
        page = self.page
        self.root.joinpath("商品.csv").write_text(
            "价格,库存,城市\n10,,甲\n20,4,乙\n,,甲\n", encoding="utf-8"
        )
        page.get_by_label("工作流起点").select_option("local")
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("查看列概览")
        expect(page.get_by_text("未找到匹配的拼图")).to_be_visible()
        self.click("关闭拼图库")
        field = page.get_by_label("数据文件", exact=True)
        field.fill("商品.csv")
        field.blur()
        self.click("运行至此")
        expect(self.result).to_be_visible(timeout=60000)
        self.click("列统计")
        table = self.result.get_by_role("table", name="列统计")
        expect(table.locator("tbody th")).to_have_text(["价格", "库存", "城市"])
        self.assert_content_width(table)
        page.set_viewport_size({"width": 390, "height": 844})
        area = self.result.locator(".result-scroll")
        self.assertGreater(area.evaluate("el => el.scrollWidth - el.clientWidth"), 0)
        table.get_by_role("columnheader").last.scroll_into_view_if_needed()
        expect(table.get_by_role("columnheader").last).to_be_in_viewport()
        page.set_viewport_size({"width": 1280, "height": 720})
        missing = self.result.get_by_label("仅看缺失列")
        missing.check()
        expect(table.locator("tbody th")).to_have_text(["价格", "库存"])
        missing.uncheck()
        self.click("自定义概览")
        dialog = page.get_by_role("dialog", name="自定义列概览")
        dialog.get_by_label("中位数").check()
        dialog.get_by_label("唯一值数").uncheck()
        dialog.get_by_label("城市").uncheck()
        self.click("应用设置")
        page.get_by_label("概览排序").select_option("missing")
        expect(table.locator("tbody th")).to_have_text(["库存", "价格"])
        expect(table).not_to_contain_text("唯一值数")
        expect(table).to_contain_text("中位数")
        with page.expect_download() as download:
            self.click("下载概览 CSV")
        with download.value.path().open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["列名"] for row in rows], ["库存", "价格"])
        self.assertEqual(float(rows[1]["中位数"]), 15)
        self.assertNotIn("唯一值数", rows[0])
        self.click("存入对象栏")
        expect(self.result).to_contain_text("已存入对象栏")
        self.click("对象栏")
        self.click("添加镜像 列概览 · v1")
        self.click("添加拼图")
        self.click("取前几行")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="中位数")).to_be_visible()
        expect(self.result.get_by_role("cell", name="库存", exact=True)).to_be_visible()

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
        self.assert_content_width(self.result.get_by_role("table", name="缺失明细"))
        expect(self.result.locator("td[data-null=true]")).to_have_text(["空值", "NaN"])
        with page.expect_download() as download:
            self.click("更多预览操作")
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
        self.assert_content_width(self.result.get_by_role("table", name="填补记录"))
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
