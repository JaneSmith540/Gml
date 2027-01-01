"""全部运行后可以回看不同分支，切换时只读取已有结果。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class RunAllTests(ServiceCase):
    def test_piece_preview_runs_only_when_needed(self):
        calls = []
        self.page.on("request", lambda request: calls.append(request.url.split("/")[-1]))
        self.click("运行并预览 鸢尾花")
        expect(self.result).to_contain_text("150 行 × 5 列", timeout=60_000)
        expect(self.result.get_by_role("group", name="数据预览")).to_be_visible()
        self.click("列统计")
        self.click("自定义概览")
        self.click("取消设置")
        self.click("关闭结果")
        self.click("预览 鸢尾花")
        expect(self.result).to_contain_text("150 行 × 5 列")
        self.click("更多预览操作")
        self.click("运行记录")
        self.click("预览 鸢尾花")
        expect(self.result.get_by_role("table", name="数据表")).to_be_visible()
        self.click("运行并预览 训练模型")
        expect(self.result.get_by_text("模型预览", exact=True)).to_be_visible(timeout=60_000)
        self.click("预览 鸢尾花")
        expect(self.result).to_contain_text("150 行 × 5 列")
        self.click("预览 训练模型")
        expect(self.result.get_by_text("模型概览", exact=True)).to_be_visible()
        self.assertEqual(calls.count("run"), 2)
        self.assertNotIn("run-all", calls)

    def test_preview_does_not_execute_exports_upstream(self):
        calls = []
        self.page.on("request", lambda request: calls.append(request.url.split("/")[-1]))
        self.click("添加拼图")
        self.page.get_by_role("button", name="导出文件").first.click()
        self.click("添加拼图")
        self.click("取前几行")
        self.click("预览 取前几行")
        expect(self.page.get_by_role("alert")).to_contain_text("预览不会写入文件")
        self.assertNotIn("run", calls)

    def test_review_branches(self):
        calls = []
        self.page.on(
            "request", lambda request: calls.append(request.url.split("/")[-1])
        )
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_be_visible(timeout=60_000)
        expect(picker).to_have_value("report")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible()
        expect(picker.locator('option[value="profile"]')).to_have_count(0)
        picker.select_option("prep")
        expect(picker).to_have_value("prep")
        picker.select_option("fit.predictions")
        expect(self.result.get_by_role("columnheader", name="预测值")).to_be_visible()
        picker.select_option("source")
        expect(self.result).to_contain_text("1–25 / 150 行")
        self.click("下一页")
        expect(self.result).to_contain_text("26–50 / 150 行")
        self.assertEqual(calls.count("run-all"), 1)
        self.assertEqual(calls.count("page"), 4)
        self.assertNotIn("run", calls)
        self.page.get_by_label("工作流起点").select_option("empty")
        expect(self.result).not_to_be_visible()
        expect(self.page.get_by_role("button", name="全部运行")).to_be_disabled()
