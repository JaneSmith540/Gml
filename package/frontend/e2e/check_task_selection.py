"""检查浏览任务、切换预测任务和实际训练。"""

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import enter, saved_params
from check_model_pieces import add_forest
from check_run import ServiceCase


class TaskPickerTests(CanvasCase):
    def test_browse_other_scenes_without_changing_training(self):
        page = self.page
        self.node("fit").click()
        task = page.get_by_label("预测任务", exact=True)
        task.select_option("regression")
        page.get_by_label("学习场景", exact=True).click()
        dialog = page.get_by_role("dialog", name="学习场景与任务")
        self.click("时间序列")
        for text in ("时间列", "预测步数", "暂未支持"):
            expect(dialog).to_contain_text(text)
        self.click("多模态学习")
        self.click("回归")
        expect(dialog).to_contain_text("暂未支持")
        expect(dialog.get_by_text("选用回归")).to_have_count(0)
        page.set_viewport_size({"width": 390, "height": 740})
        self.click("目标检测")
        expect(dialog.get_by_text("图像、物体类别和位置标注")).to_be_in_viewport()
        expect(dialog).to_be_in_viewport(ratio=1)
        self.click("扩展任务")
        self.click("聚类")
        expect(dialog).to_contain_text("簇数")
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        expect(task).to_have_value("regression")
        expect(page.locator(".task-metrics")).to_contain_text("RMSE")

    def test_switch_between_classification_tasks_keeps_model_options(self):
        page = self.page
        self.node("fit").click()
        task = page.get_by_label("预测任务", exact=True)
        task.select_option("binary")
        page.locator(".tuning > summary").click()
        enter(page, "最大迭代次数", "123")
        for name in ("classification", "multiclass"):
            task.select_option(name)
            expect(page.get_by_label("最大迭代次数", exact=True)).to_have_value("123")
        page.reload()
        self.node("fit").click()
        expect(task).to_have_value("multiclass")
        self.assertEqual(saved_params(self)["kwargs"], {"max_iter": 123})

    def test_shared_model_is_not_replaced_when_task_changes(self):
        page = self.page
        add_forest(self)
        task = page.get_by_label("预测任务", exact=True)
        task.select_option("regression")
        expect(page.get_by_role("alert")).to_contain_text("上游算法仅适用于分类")
        task.select_option("multiclass")
        expect(page.get_by_role("alert")).to_have_count(0)
        expect(page.get_by_label("算法", exact=True)).to_have_count(0)
        self.node("define").click()
        expect(page.get_by_label("树的最大深度", exact=True)).to_have_value("3")


class TaskRunTests(ServiceCase):
    def test_select_multiclass_and_run_iris(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("学习场景", exact=True).click()
        self.click("多分类")
        self.click("选用多分类")
        expect(page.get_by_label("预测任务", exact=True)).to_have_value("multiclass")
        expect(page.locator(".task-metrics")).to_contain_text("准确率")
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        search = dialog.get_by_label("搜索算法", exact=True)
        search.fill("rf")
        choices = dialog.get_by_role("listbox").get_by_role("option")
        expect(choices).to_have_count(1)
        expect(choices).to_contain_text("RandomForestClassifier")
        search.press("Enter")
        self.node("report").click()
        self.click("运行至此")
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible(timeout=60_000)
        params = saved_params(self)
        self.assertEqual(params["task"], "multiclass")
        self.assertEqual(params["algorithm"], "RandomForestClassifier")
