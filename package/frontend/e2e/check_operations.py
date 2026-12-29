"""搜索独立算法，检查切换参数和计算结果。"""

from playwright.sync_api import expect

from check_model_parameters import enter
from check_run import ServiceCase


class OperationTests(ServiceCase):
    def test_search_switch_undo_and_run(self):
        page = self.page
        self.node("source").click()
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("KMeans")
        self.click("算法处理")
        task = page.get_by_label("任务", exact=True)
        method = page.get_by_label("算法", exact=True)
        params = page.get_by_label("算法参数", exact=True)
        expect(task).to_have_value("clustering")
        expect(method).to_have_value("KMeans")
        expect(self.node("sklearnoperation")).to_contain_text("K 均值")
        page.locator(".extra > summary").click()
        enter(page, "算法参数", '{"n_clusters": 3}')
        task.select_option("density_estimation")
        expect(params).to_have_value("{}")
        self.click("撤销")
        expect(method).to_have_value("KMeans")
        expect(params).to_have_value('{\n  "n_clusters": 3\n}')
        search = page.get_by_label("搜索算法", exact=True)
        search.fill("IsolationForest")
        search.press("Enter")
        expect(task).to_have_value("anomaly_detection")
        expect(method).to_have_value("IsolationForest")
        expect(self.node("sklearnoperation")).to_contain_text("孤立森林")
        expect(params).to_have_value("{}")
        self.click("运行至此")
        expect(self.result).to_contain_text("异常分数", timeout=20000)
