"""分类评估用同一批预测展示数量、行占比和可下载的图片。"""

from xml.etree import ElementTree

from playwright.sync_api import expect

from check_run import ServiceCase


class ConfusionMatrixTests(ServiceCase):
    def test_matrix_values_and_download(self):
        calls = []
        self.page.on("request", lambda req: calls.append(req.url.split("/")[-1]))
        self.click("全部运行")
        chart = self.result.get_by_role("img", name="混淆矩阵")
        expect(chart).to_be_visible(timeout=60_000)
        expect(chart).to_contain_text("真实类别")
        expect(chart).to_contain_text("预测类别")
        expect(self.result).to_contain_text("30 个样本")
        expect(self.result).to_contain_text("宏平均 F1")
        cells = chart.locator("g[transform] text")
        expect(cells).to_have_count(9)
        counts = [int(value) for value in cells.all_text_contents()]
        self.assertEqual(sum(counts), 30)
        self.assertEqual(sum(counts[::4]), 28)
        self.click("行占比")
        expect(cells.first).to_have_text("100.0%")
        with self.page.expect_download() as saved:
            self.click("下载混淆矩阵")
        self.assertEqual(saved.value.suggested_filename, "混淆矩阵.svg")
        root = ElementTree.parse(saved.value.path()).getroot()
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg")
        self.assertIn("100.0%", "".join(root.itertext()))
        self.click("样本数")
        expect(cells.first).to_have_text(str(counts[0]))
        self.assertEqual(calls.count("run-all"), 1)
        self.assertNotIn("run", calls)

    def test_selecting_a_fold_keeps_overall_matrix(self):
        self.node("split").click()
        self.page.get_by_label("划分方式", exact=True).select_option("kfold")
        self.click("全部运行")
        chart = self.result.get_by_role("img", name="混淆矩阵")
        expect(chart).to_be_visible(timeout=60_000)
        expect(self.result).to_contain_text("整体混淆矩阵")
        text = chart.text_content()
        self.result.get_by_label("预览折").select_option("3")
        expect(self.result).to_contain_text("1–1 / 1 行")
        self.assertEqual(chart.text_content(), text)
        expect(self.result).to_contain_text("150 个样本")
