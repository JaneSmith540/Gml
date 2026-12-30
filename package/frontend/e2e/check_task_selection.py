"""检查浏览任务、切换预测任务和实际训练。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import enter, saved_params
from check_model_pieces import add_forest
from check_run import ServiceCase


class TaskPickerTests(CanvasCase):
    def test_browse_tasks_without_changing_training(self):
        page = self.page
        self.node("fit").click()
        self.choose_task("回归")
        task = page.get_by_label("预测任务", exact=True)
        labels = page.locator(".controls .field > label").all_text_contents()
        self.assertEqual(labels[:4], ["预测任务", "回归类型", "输入模态", "目标列"])
        task.click()
        dialog = page.get_by_role("dialog", name="选择预测任务")
        items = dialog.get_by_role("group", name="预测任务列表").get_by_role("button")
        expect(items).to_have_text(
            [
                "分类",
                "回归",
                "时间序列预测",
                "目标检测",
                "分割",
                "实体识别",
                "匹配",
                "检索",
                "排序",
                "特征提取",
                "聚类",
                "降维",
                "异常检测",
                "密度估计",
            ]
        )
        self.click("时间序列预测")
        for text in ("时间列", "预测步数", "选用时间序列预测"):
            expect(dialog).to_contain_text(text)
        page.set_viewport_size({"width": 390, "height": 740})
        self.click("目标检测")
        expect(dialog).to_contain_text("暂未支持")
        expect(dialog.get_by_text("选用目标检测")).to_have_count(0)
        expect(dialog.get_by_text("物体在哪里", exact=False)).to_be_in_viewport()
        expect(dialog).to_be_in_viewport(ratio=1)
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        expect(task).to_have_text("回归")
        expect(page.locator(".task-metrics")).to_contain_text("RMSE")

    def test_extraction_points_to_a_separate_piece(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        dialog.get_by_label("搜索算法").fill("特征提取")
        expect(dialog.get_by_role("status")).to_contain_text("选择「提取特征」")
        page.keyboard.press("Escape")
        page.get_by_label("预测任务", exact=True).click()
        self.click("特征提取")
        dialog = page.get_by_role("dialog", name="选择预测任务")
        expect(dialog).to_contain_text("独立拼图")
        expect(dialog).not_to_contain_text("暂未支持")
        expect(dialog.get_by_text("选用特征提取")).to_have_count(0)
        page.keyboard.press("Escape")
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("特征提取")
        self.click("提取特征")
        for label in ("图片列", "文本列"):
            column = page.get_by_label(label, exact=True)
            column.select_option(label="手填列名…")
            manual = page.get_by_label("手填" + label)
            manual.fill("样本")
            manual.blur()
            expect(column).to_have_value("样本")
            column.select_option("")
            expect(column).to_have_value("")

    def test_matching_points_to_the_text_similarity_piece(self):
        page = self.page
        self.node("fit").click()
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        dialog.get_by_label("搜索算法").fill("文本匹配")
        expect(dialog.get_by_role("status")).to_contain_text("选择「文本相似度」")
        page.keyboard.press("Escape")
        page.get_by_label("预测任务", exact=True).click()
        self.click("匹配")
        dialog = page.get_by_role("dialog", name="选择预测任务")
        expect(dialog).to_contain_text("独立拼图")
        expect(dialog).to_contain_text("选择「文本相似度」")

    def test_legacy_task_keeps_parameters_until_input_or_task_changes(self):
        page = self.page
        self.click("JSON")
        draft = page.get_by_label("工作流 JSON 草稿")
        graph = json.loads(draft.input_value())
        original = {
            "task": "text_classification",
            "text_column": "描述",
            "kwargs": {"C": 2},
        }
        graph["nodes"]["fit"]["params"] = original
        draft.fill(json.dumps(graph, ensure_ascii=False))
        self.click("应用到画布")
        self.node("fit").click()
        expect(page.get_by_label("预测任务", exact=True)).to_have_text("分类")
        expect(page.get_by_label("输入模态", exact=True)).to_have_value("text")
        page.locator(".tuning > summary").click()
        expect(page.get_by_label("正则化强度的倒数", exact=True)).to_have_value("2")
        self.assertEqual(saved_params(self), original)
        self.click("应用到画布")
        self.node("fit").click()
        page.get_by_label("分类类型", exact=True).select_option("binary")
        params = saved_params(self)
        self.assertEqual(params, {**original, "task": "binary", "modalities": ["text"]})

    def test_text_tasks_switch_model_and_metrics(self):
        page = self.page
        self.node("fit").click()
        task = page.get_by_label("预测任务", exact=True)
        algorithm = page.get_by_label("算法", exact=True)
        column = page.get_by_label("文本列", exact=True)
        algorithm.click()
        dialog = page.get_by_role("dialog", name="选择算法")
        dialog.get_by_label("搜索算法").fill("文本")
        expect(dialog.get_by_role("status")).to_contain_text(
            "将「输入模态」设为「文本」"
        )
        page.keyboard.press("Escape")
        self.choose_task("分类")
        page.get_by_label("输入模态", exact=True).select_option("text")
        expect(task).to_have_text("分类")
        expect(algorithm).to_contain_text("TF-IDF")
        expect(column).to_be_enabled()
        expect(page.get_by_label("目标列", exact=True)).to_be_disabled()
        algorithm.click()
        expect(dialog.get_by_label("数据模态")).to_have_value("text")
        expect(dialog.get_by_role("listbox").get_by_role("option")).to_have_count(1)
        page.keyboard.press("Escape")
        self.choose_task("回归")
        expect(algorithm).to_contain_text("岭回归")
        expect(page.locator(".task-metrics")).to_contain_text("RMSE")
        expect(column).to_be_enabled()
        algorithm.click()
        choices = dialog.get_by_role("listbox").get_by_role("option")
        expect(choices).to_have_count(1)
        expect(choices).to_contain_text("TfidfRidge")
        page.keyboard.press("Escape")
        self.choose_task("自动判断")
        expect(column).to_have_count(0)
        expect(algorithm).to_contain_text("线性模型")

    def test_image_tasks_share_column_and_switch_model_and_metrics(self):
        page = self.page
        self.node("fit").click()
        self.choose_task("分类")
        page.get_by_label("输入模态", exact=True).select_option("image")
        column = page.get_by_label("图片列", exact=True)
        expect(column).to_be_enabled()
        expect(page.get_by_label("文本列", exact=True)).to_have_count(0)
        algorithm = page.get_by_label("算法", exact=True)
        task = page.get_by_label("预测任务", exact=True)
        expect(algorithm).to_contain_text("逻辑回归")
        expect(page.locator(".task-metrics")).to_contain_text("准确率")
        self.choose_task("回归")
        expect(column).to_be_enabled()
        expect(algorithm).to_contain_text("岭回归")
        expect(page.locator(".task-metrics")).to_contain_text("RMSE")
        self.choose_task("分类", "二分类")
        expect(task).to_have_text("分类")
        page.get_by_label("输入模态", exact=True).select_option("text")
        expect(column).to_have_count(0)
        expect(page.get_by_label("文本列", exact=True)).to_be_enabled()

    def test_image_text_tasks_keep_both_columns_and_switch_model(self):
        page = self.page
        self.node("fit").click()
        algorithm = page.get_by_label("算法", exact=True)
        algorithm.click()
        dialog = page.get_by_role("dialog", name="选择算法")
        dialog.get_by_label("搜索算法").fill("图文")
        expect(dialog.get_by_role("status")).to_contain_text(
            "将「输入模态」设为「图像 + 文本」"
        )
        page.keyboard.press("Escape")
        self.choose_task("分类")
        page.get_by_label("输入模态", exact=True).select_option("image+text")
        expect(page.get_by_label("图片列", exact=True)).to_be_enabled()
        expect(page.get_by_label("文本列", exact=True)).to_be_enabled()
        expect(page.get_by_label("目标列", exact=True)).to_be_disabled()
        expect(page.locator(".task-metrics")).to_contain_text("准确率")
        expect(algorithm).to_contain_text("彩色像素 + 字符 TF-IDF")
        algorithm.click()
        expect(dialog.get_by_label("数据模态")).to_have_value("image+text")
        choices = dialog.get_by_role("listbox").get_by_role("option")
        expect(choices).to_have_count(1)
        expect(choices).to_contain_text("PixelTfidfLogisticRegression")
        page.keyboard.press("Escape")
        self.choose_task("回归")
        expect(page.get_by_label("图片列", exact=True)).to_be_enabled()
        expect(page.get_by_label("文本列", exact=True)).to_be_enabled()
        expect(page.locator(".task-metrics")).to_contain_text("RMSE")
        expect(algorithm).to_contain_text("岭回归")
        algorithm.click()
        expect(choices).to_have_count(1)
        expect(choices).to_contain_text("PixelTfidfRidge")
        page.keyboard.press("Escape")
        params = saved_params(self)
        self.assertEqual(params["task"], "regression")
        self.assertEqual(params["modalities"], ["image", "text"])

    def test_define_filters_complete_input_combinations(self):
        self.click("添加拼图")
        self.click("定义模型")
        self.page.get_by_label("算法", exact=True).click()
        dialog = self.page.get_by_role("dialog", name="选择算法")
        inputs = dialog.get_by_label("数据模态")
        inputs.select_option(label="图像 + 文本")
        options = dialog.get_by_role("listbox").get_by_role("option")
        dialog.get_by_label("搜索算法").fill("图文")
        expect(options).to_have_count(2)
        filters = dialog.get_by_role("group", name="按任务筛选")
        filters.get_by_role("button", name="回归", exact=True).click()
        expect(options).to_have_count(1)
        expect(options).to_contain_text("PixelTfidfRidge")
        for modality in ("text", "image"):
            inputs.select_option(modality)
            expect(options).to_have_count(0)

    def test_forecast_uses_raw_columns_and_restores_tabular_defaults(self):
        page = self.page
        self.node("fit").click()
        task = page.get_by_label("预测任务", exact=True)
        algorithm = page.get_by_label("算法", exact=True)
        time = page.get_by_label("时间列", exact=True)
        expect(time).to_have_count(0)
        self.choose_task("时间序列预测")
        expect(task).to_have_text("时间序列预测")
        expect(algorithm).to_contain_text("末值预测")
        expect(page.get_by_label("目标列", exact=True)).to_be_disabled()
        expect(time).to_be_enabled()
        expect(page.get_by_label("序列标识列", exact=True)).to_be_enabled()
        expect(page.get_by_label("预测步数", exact=True)).to_have_value("1")
        expect(page.get_by_label("随机种子", exact=True)).to_have_count(0)
        algorithm.click()
        dialog = page.get_by_role("dialog", name="选择算法")
        expect(dialog.get_by_label("数据模态")).to_have_value("time_series")
        expect(dialog.get_by_role("listbox").get_by_role("option")).to_have_count(3)
        page.keyboard.press("Escape")
        self.choose_task("自动判断")
        expect(algorithm).to_contain_text("线性模型")
        expect(time).to_have_count(0)

    def test_define_and_search_time_series_algorithms(self):
        page = self.page
        self.click("添加拼图")
        self.click("定义模型")
        page.get_by_label("算法", exact=True).click()
        dialog = page.get_by_role("dialog", name="选择算法")
        inputs = dialog.get_by_label("数据模态")
        options = dialog.get_by_role("listbox").get_by_role("option")
        inputs.select_option("time_series")
        expect(options).to_have_count(3)
        search = dialog.get_by_label("搜索算法")
        search.fill("时间序列 GML 周期")
        expect(options).to_have_count(1)
        expect(options).to_contain_text("SeasonalNaiveForecaster")
        search.press("Enter")
        expect(page.get_by_role("alert")).to_have_count(0)
        expect(page.get_by_label("随机种子", exact=True)).to_have_count(0)
        page.locator(".tuning > summary").click()
        expect(page.get_by_label("周期长度", exact=True)).to_have_value("7")
        enter(page, "周期长度", "3")
        interval = page.get_by_label("预测区间", exact=True)
        expect(interval).to_have_value("null")
        interval.select_option("90%")
        page.reload()
        self.node("define").click()
        expect(page.get_by_label("周期长度", exact=True)).to_have_value("3")
        expect(interval).to_have_value("90%")

    def test_switch_between_classification_tasks_keeps_model_options(self):
        page = self.page
        self.node("fit").click()
        self.choose_task("分类", "二分类")
        subtype = page.get_by_label("分类类型", exact=True)
        page.locator(".tuning > summary").click()
        enter(page, "最大迭代次数", "123")
        self.choose_task("时间序列预测")
        expect(page.get_by_role("alert")).to_contain_text("请更换算法或预测任务")
        self.choose_task("分类")
        for name in ("classification", "multiclass"):
            subtype.select_option(name)
            expect(page.get_by_label("最大迭代次数", exact=True)).to_have_value("123")
        page.reload()
        self.node("fit").click()
        expect(subtype).to_have_value("multiclass")
        self.assertEqual(saved_params(self)["kwargs"], {"max_iter": 123})

    def test_shared_model_is_not_replaced_when_task_changes(self):
        page = self.page
        add_forest(self)
        self.choose_task("回归")
        expect(page.get_by_role("alert")).to_contain_text("上游算法仅适用于分类")
        self.choose_task("分类", "多分类")
        expect(page.get_by_role("alert")).to_have_count(0)
        expect(page.get_by_label("算法", exact=True)).to_have_count(0)
        self.node("define").click()
        expect(page.get_by_label("树的最大深度", exact=True)).to_have_value("3")


class TaskRunTests(ServiceCase):
    def test_text_similarity_changes_match_when_threshold_changes(self):
        page = self.page
        page.get_by_label("工作流起点").select_option("local")
        with page.expect_file_chooser() as selected:
            self.click("选择本机文件")
        selected.value.set_files(
            {
                "name": "配对.csv",
                "mimeType": "text/csv",
                "buffer": "原文,改写\n甲乙,甲乙丙\n".encode(),
            }
        )
        uploaded = page.get_by_role("complementary").get_by_text("配对.csv", exact=True)
        expect(uploaded).to_be_visible()
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("文本匹配")
        self.click("文本相似度")
        page.get_by_label("第一列文本", exact=True).select_option("原文")
        page.get_by_label("第二列文本", exact=True).select_option("改写")
        expect(page.get_by_label("匹配阈值", exact=True)).to_have_value("0.8")
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="false")).to_be_visible()
        expect(self.result.get_by_role("columnheader", name="相似度")).to_be_visible()
        enter(page, "匹配阈值", "0.7")
        self.click("运行至此")
        expect(self.result.get_by_role("cell", name="true")).to_be_visible()

    def test_select_multiclass_and_run_iris(self):
        page = self.page
        self.node("fit").click()
        self.choose_task("分类", "多分类")
        expect(page.get_by_label("预测任务", exact=True)).to_have_text("分类")
        expect(page.get_by_label("分类类型", exact=True)).to_have_value("multiclass")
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
        expect(self.result.get_by_text("准确率", exact=True)).to_be_visible(
            timeout=60_000
        )
        params = saved_params(self)
        self.assertEqual(params["task"], "multiclass")
        self.assertEqual(params["algorithm"], "RandomForestClassifier")
