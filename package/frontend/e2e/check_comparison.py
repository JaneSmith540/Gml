"""在同一份验证数据上并排查看两种模型。"""

import json

from playwright.sync_api import expect

from check_run import ServiceCase


class ComparisonTests(ServiceCase):
    def test_compare_models_after_running_every_branch(self):
        page = self.page
        self.click("JSON")
        draft = page.get_by_label("工作流 JSON 草稿")
        graph = json.loads(draft.input_value())
        graph["nodes"]["tree"] = {
            "type": "table.Fit@1",
            "name": "浅层树",
            "inputs": {"data": "prep"},
            "params": {"algorithm": "tree", "max_depth": 2},
        }
        graph["nodes"]["other"] = {
            "type": "table.Evaluate@1",
            "inputs": {"data": "tree.predictions"},
        }
        draft.fill(json.dumps(graph, ensure_ascii=False))
        self.click("应用到画布")
        self.click("全部运行")
        switch = self.result.get_by_role("button", name="模型对比")
        expect(switch).to_be_visible(timeout=60_000)
        switch.click()
        table = self.result.get_by_role("table", name="分类模型对比")
        expect(table).to_contain_text("浅层树")
        expect(table).to_contain_text("LogisticRegression")
        expect(table).to_contain_text("宏平均 F1")
        expect(table.get_by_text("30 行", exact=True)).to_have_count(2)
        expect(self.result).to_contain_text("评估样本一致")
        self.assert_content_width(table)
        self.click("运行记录")
        expect(table).not_to_be_visible()
        expect(self.result).to_contain_text("本次执行")
