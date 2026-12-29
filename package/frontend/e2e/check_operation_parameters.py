"""算法处理的常用参数和高级 JSON 应始终一致。"""

import json

from playwright.sync_api import expect

from check_canvas import CanvasCase
from check_model_parameters import enter


class OperationParameterTests(CanvasCase):
    def test_change_count_and_switch_to_boolean_controls(self):
        page = self.page
        self.node("source").click()
        self.click("添加拼图")
        self.click("算法处理")
        count = page.get_by_label("簇数", exact=True)
        expect(count).to_have_value("2")
        enter(page, "簇数", "0")
        expect(page.get_by_role("alert")).to_contain_text("不小于 1")
        enter(page, "簇数", "3")
        page.locator(".extra > summary").click()
        raw = page.get_by_label("算法参数", exact=True)
        self.assertEqual(json.loads(raw.input_value()), {"n_clusters": 3})
        enter(page, "算法参数", '{"n_clusters": 4, "random_state": 42}')
        expect(count).to_have_value("4")
        self.click("重置簇数")
        self.assertEqual(json.loads(raw.input_value()), {"random_state": 42})

        search = page.get_by_label("搜索算法", exact=True)
        search.fill("StandardScaler")
        search.press("Enter")
        expect(count).to_have_count(0)
        mean = page.get_by_label("减去均值", exact=True)
        expect(mean).to_be_checked()
        mean.uncheck()
        self.assertEqual(json.loads(raw.input_value()), {"with_mean": False})
        self.click("撤销")
        expect(mean).to_be_checked()
        expect(raw).to_have_value("{}")
