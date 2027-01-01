"""切换已运行的拼图，分别保存处理规则与模型。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class SaveModelTests(ServiceCase):
    use_output = True

    def test_save_rules_and_model_from_one_run(self):
        self.click("全部运行")
        picker = self.result.get_by_label("查看拼图结果")
        expect(picker).to_be_visible(timeout=60_000)
        picker.select_option("prep")
        self.click("更多预览操作")
        self.click("保存预处理器")
        expect(
            self.page.get_by_text("preprocessor.joblib", exact=False).first
        ).to_be_visible()
        self.assertEqual(len(list(self.root.glob("*/preprocessor.joblib"))), 1)
        self.assertFalse(list(self.root.glob("*/model.joblib")))
        picker.select_option("fit")
        self.click("保存模型")
        expect(self.page.get_by_text("model.joblib", exact=False).first).to_be_visible()
        self.assertEqual(len(list(self.root.glob("*/model.joblib"))), 1)
        self.assertEqual(len(list(self.root.glob("*/preprocessor.joblib"))), 2)
        picker.select_option("fit.predictions")
        expect(picker).to_have_value("fit.predictions")
        expect(self.page.get_by_role("button", name="保存模型")).to_have_count(0)
