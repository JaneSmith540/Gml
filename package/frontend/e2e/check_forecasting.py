"""用门店示例核对原始时间列、未来销量和历史回测。"""

from pathlib import Path

from playwright.sync_api import expect

from check_run import ServiceCase


class ForecastingTests(ServiceCase):
    def test_local_sales_and_shared_definition(self):
        page = self.page
        examples = Path(__file__).resolve().parents[3] / "examples"
        graph = examples / "time-series-forecasting.gml.json"
        page.get_by_label("工作流起点").select_option("empty")
        self.click("JSON")
        with page.expect_file_chooser() as selected:
            self.click("导入 JSON")
        selected.value.set_files(graph)
        expect(page.get_by_label("工作流 JSON 草稿")).to_have_value(
            graph.read_text(encoding="utf-8")
        )
        self.click("应用到画布")
        self.node("source").click()
        with page.expect_file_chooser() as uploaded:
            self.click("选择本机文件")
        uploaded.value.set_files(examples / "store-sales.csv")
        expect(
            page.get_by_role("complementary").get_by_text("store-sales.csv", exact=True)
        ).to_be_visible()
        self.node("backtest").click()
        expect(page.get_by_label("预测任务", exact=True)).to_have_value("forecasting")
        expect(page.get_by_label("时间列", exact=True)).to_have_value(
            "日期", timeout=30_000
        )
        expect(page.get_by_label("序列标识列", exact=True)).to_have_value("门店")
        expect(page.get_by_label("目标列", exact=True)).to_have_value("销量")
        self.node("fit").click()
        expect(page.get_by_label("预测步数", exact=True)).to_have_value("7")
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_be_visible(timeout=60_000)
        picker.select_option("future")
        expect(self.result.get_by_role("columnheader", name="预计销量")).to_be_visible()
        expect(self.result.get_by_role("cell", name="2026-07-05")).to_have_count(2)
        expect(self.result.get_by_role("columnheader", name="实际值")).to_have_count(0)
        picker.select_option("backtest.predictions")
        expect(self.result.get_by_role("columnheader", name="实际值")).to_be_visible()
        expect(self.result.get_by_role("columnheader", name="折号")).to_be_visible()
        picker.select_option("report")
        expect(self.result.get_by_text("均方根误差 RMSE", exact=True)).to_be_visible()
        page.reload()
        self.node("fit").click()
        expect(page.get_by_label("序列标识列", exact=True)).to_have_value("门店")
        self.node("future").click()
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="2026-06-29")).to_have_count(
            2, timeout=60_000
        )
