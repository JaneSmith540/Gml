"""从缓存或表头自动读取列名，检查默认选项、手填和多选。"""

import json

from playwright.sync_api import expect

from check_run import ServiceCase


class ColumnTests(ServiceCase):
    use_directory = True

    def field(self, label):
        return self.page.locator(".field").filter(
            has=self.page.get_by_label(label, exact=True)
        )

    def column(self, name):
        return self.page.get_by_role("button", name=name, exact=True)

    def ready(self):
        expect(self.page.get_by_text("手填列名…", exact=True)).to_have_count(
            0, timeout=15000
        )

    def test_read_connected_output_and_change_source(self):
        page = self.page
        targets = []
        page.on(
            "request",
            lambda request: targets.append(request.post_data_json["target"])
            if request.url.endswith("/api/column-hints")
            else None,
        )
        self.node("prep").click()
        target = page.get_by_label("目标列", exact=True)
        expect(target).to_have_text("target（自动）", timeout=15000)
        target.click()
        self.field("目标列").get_by_role("checkbox", name="target").check()
        expect(target).to_have_text("target")
        ignore = page.get_by_label("忽略的列", exact=True)
        ignore.click()
        expect(self.field("目标列").get_by_role("checkbox", name="target")).to_be_hidden()
        first = page.get_by_role("checkbox", name="sepal width (cm)")
        second = page.get_by_role("checkbox", name="petal width (cm)")
        first.check()
        second.check()
        expect(first).to_be_checked()
        expect(ignore.locator("span")).to_have_text("sepal width (cm), petal width (cm)")
        expect(ignore.locator("strong")).to_have_text("2 列")
        first.uncheck()
        expect(second).to_be_checked()
        expect(ignore).to_have_text("petal width (cm)")
        second.uncheck()
        expect(ignore).to_have_text("选择列…")
        second.press("Escape")
        expect(ignore).to_be_focused()
        expect(second).to_be_hidden()
        self.assertEqual(targets, ["split.first"])
        page.locator(".incoming > summary").click()
        page.get_by_label("学习规则的数据", exact=True).select_option("split.second")
        expect(target).to_have_text("target")
        self.assertEqual(targets, ["split.first", "split.second"])
        expect(self.result).not_to_be_visible()
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("导出文件")
        page.get_by_role("button", name="导出文件").first.click()
        # 重新打开「处理特征」会自动读取原先连接的第二张切片。
        # 等这次读取完成后再切换，避免用点击速度决定请求次数。
        self.node("prep").click()
        expect(target).to_have_text("target")
        expected = ["split.first", "split.second", "split.second"]
        self.assertEqual(targets, expected)
        page.locator(".incoming > summary").click()
        page.get_by_label("学习规则的数据", exact=True).select_option("export.output")
        expect(page.get_by_text("读取列名不会执行导出", exact=False)).to_be_visible()
        self.assertEqual(targets, expected)

    def test_column_rules_follow_defaults_and_survive_reload(self):
        page = self.page
        self.node("prep").click()
        first, second = "sepal length (cm)", "petal width (cm)"
        add = page.get_by_label("添加列设置", exact=True)
        expect(add).to_be_enabled(timeout=15000)
        expect(add.locator("option[value='target']")).to_have_count(0)
        add.select_option(first)
        expect(add.locator(f"option[value='{first}']")).to_have_count(0)
        fill = page.get_by_label(f"{first} 的缺失值")
        expect(fill.locator("option")).to_have_text(
            ["默认 · 中位数", "中位数", "平均数", "填 0", "不填补"]
        )
        page.get_by_label("数值列填补").select_option("keep")
        expect(fill.locator("option:checked")).to_have_text("默认 · 不填补")
        fill.select_option("mean")
        page.get_by_label("标准化方法", exact=True).select_option("none")
        scale = page.get_by_label(f"{first} 的标准化", exact=True)
        scale.select_option("custom")
        formula = page.get_by_label(f"{first} 的标准化公式")
        formula.fill("x - min")
        formula.blur()
        add.select_option(second)
        page.get_by_label(f"{second} 的标准化", exact=True).select_option("minmax")
        page.reload()
        self.node("prep").click()
        expect(formula).to_have_value("x - min")
        expect(fill).to_have_value("mean")
        self.click(f"移除「{second}」的设置")
        self.click("运行至此")
        expect(self.result).to_contain_text("4 个特征", timeout=60000)
        self.click("JSON")
        graph = json.loads(page.get_by_label("工作流 JSON 草稿").input_value())
        self.assertEqual(
            graph["nodes"]["prep"]["params"]["column_rules"],
            {first: {"fill": "mean", "formula": "x - min"}},
        )

    def test_column_rules_for_local_table(self):
        (self.root / "样本.csv").write_text(
            "价格,库存,城市\n10,4,甲\n20,,乙\n,,\n", encoding="utf-8"
        )
        page = self.page
        self.click("JSON")
        draft = page.get_by_label("工作流 JSON 草稿")
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
                "prep": {"type": "table.Prepare@1", "inputs": {"data": "source"}},
            },
        }
        draft.fill(json.dumps(graph))
        draft.press("Control+Enter")
        self.node("prep").click()
        page.get_by_label("数值列填补").select_option("keep")
        page.get_by_label("标准化方法", exact=True).select_option("none")
        add = page.get_by_label("添加列设置", exact=True)
        add.select_option("价格")
        page.get_by_label("价格 的缺失值").select_option("median")
        page.get_by_label("价格 的标准化", exact=True).select_option("minmax")
        add.select_option("城市")
        page.get_by_label("城市 的缺失值").select_option("constant")
        expect(page.get_by_label("城市 的标准化")).to_have_count(0)
        self.click("运行至此")
        expect(self.result).to_contain_text("城市=（缺失）", timeout=60000)
        expect(self.result.get_by_role("cell", name="0.5", exact=True)).to_be_visible()
        expect(self.result.get_by_role("columnheader", name="库存")).to_contain_text(
            "2 个缺失值"
        )
        expect(page.get_by_label("城市 的缺失值").locator("option")).to_have_text(
            ["默认 · 最常见的类别", "最常见的类别", "单独作为一类", "无"]
        )
        page.get_by_label("城市 的缺失值").select_option(label="无")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="城市=甲")).to_contain_text(
            "1 个缺失值"
        )
        expect(self.result).not_to_contain_text("城市=（缺失）")
        page.get_by_label("类别列填补", exact=True).select_option(label="无")
        page.get_by_label("城市 的缺失值").select_option("")
        page.reload()
        self.node("prep").click()
        expect(page.get_by_label("类别列填补", exact=True)).to_have_value("keep")
        expect(page.get_by_label("价格 的标准化", exact=True)).to_have_value("minmax")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="城市=乙")).to_contain_text(
            "1 个缺失值"
        )

    def test_ignore_multiple_columns_after_reload(self):
        page = self.page
        self.node("prep").click()
        ignore = page.get_by_label("忽略的列", exact=True)
        expect(ignore).to_have_text("选择列…", timeout=15000)
        ignore.click()
        for name in ("sepal length (cm)", "sepal width (cm)"):
            page.get_by_role("checkbox", name=name).check()
        page.reload()
        self.node("prep").click()
        expect(ignore.locator("strong")).to_have_text("2 列", timeout=15000)
        self.node("fit").click()
        self.click("运行至此")
        expect(self.result.locator(".result-names code")).to_have_text(
            ["petal length (cm)", "petal width (cm)"], timeout=60000
        )

    def test_ignore_columns_from_prepared_features(self):
        page = self.page
        self.click("JSON")
        draft = page.get_by_label("工作流 JSON 草稿")
        graph = json.loads(draft.input_value())
        graph["nodes"]["next"] = {
            "type": "table.Prepare@1",
            "inputs": {"data": "prep.prepared"},
        }
        draft.fill(json.dumps(graph))
        draft.press("Control+Enter")
        self.node("next").click()
        self.click("运行上游，读取列名")
        ignore = page.locator(".column-multi").get_by_label("忽略的列", exact=True)
        expect(ignore).to_be_visible(timeout=60000)
        ignore.click()
        expect(page.get_by_role("checkbox", name="target")).to_have_count(0)
        for name in ("sepal length (cm)", "petal length (cm)"):
            page.get_by_role("checkbox", name=name).check()
        self.click("运行至此")
        expect(self.result).to_contain_text("2 个特征", timeout=30000)

    def test_prepared_target_and_upstream_link(self):
        self.node("fit").click()
        target = self.page.get_by_label("目标列", exact=True)
        expect(target).to_be_disabled()
        expect(target.locator("option:checked")).to_have_text("target（自动）")
        expect(self.page.get_by_label("忽略的列")).to_have_count(0)
        self.click("在处理特征中修改目标列")
        expect(target).to_have_text("target（自动）")
        target.click()
        self.field("目标列").get_by_role("checkbox", name="sepal width (cm)").check()
        self.node("fit").click()
        expect(target.locator("option:checked")).to_have_text(
            "sepal width (cm)（自动）"
        )
        self.click("撤销")
        expect(target).to_have_text("target（自动）")
        self.node("fit").click()
        expect(target.locator("option:checked")).to_have_text("target（自动）")

    def test_predictions_only_read_after_user_request(self):
        self.node("report").click()
        expect(
            self.page.get_by_role("button", name="运行上游，读取列名")
        ).to_be_visible()
        self.page.get_by_label("实际值列", exact=True).select_option(label="手填列名…")
        manual = self.page.get_by_label("手填实际值列")
        manual.fill("手填列名")
        manual.blur()
        expect(self.result).not_to_be_visible()
        self.click("运行上游，读取列名")
        expect(self.field("实际值列").get_by_role("alert")).to_be_visible(timeout=60000)
        self.node("split").click()
        self.node("report").click()
        self.ready()
        expect(self.field("实际值列").get_by_role("alert")).to_be_visible()

    def test_column_defaults_follow_split(self):
        page = self.page
        self.node("split").click()
        target = page.get_by_label("目标列", exact=True)
        expect(target).to_have_value("target")
        self.ready()
        target.select_option("")
        expect(target.locator("option:checked")).to_have_text("不指定目标列")
        page.get_by_label("预测任务", exact=True).select_option("regression")
        name = "sepal width (cm)"
        target.select_option(name)
        self.node("prep").click()
        expect(target).to_have_text(name + "（自动）")
        target.click()
        options = self.field("目标列")
        first = options.get_by_role("checkbox", name="target", exact=True)
        second = options.get_by_role("checkbox", name="petal width (cm)")
        first.check()
        expect(target).to_have_text("target")
        second.check()
        expect(target.locator("strong")).to_have_text("2 列")
        first.uncheck()
        expect(target).to_have_text("petal width (cm)")
        second.uncheck()
        expect(target).to_have_text(name + "（自动）")
        self.node("fit").click()
        expect(target.locator("option:checked")).to_have_text(name + "（自动）")
        self.node("report").click()
        for label in ("实际值", "预测值"):
            expect(page.get_by_role("combobox", name=label + "列")).to_have_value(label)

    def test_id_column_defaults(self):
        for piece, label, default in [
            ("预测新数据", "保留的编号列", "使用原行号"),
            ("导出文件", "编号列（可选）", "保留原行序"),
        ]:
            self.click("添加拼图")
            self.page.get_by_role("button", name=piece).first.click()
            field = self.page.get_by_role("combobox", name=label, exact=True)
            expect(field.locator("option:checked")).to_have_text(default)

    def test_local_file_and_rename(self):
        page = self.page
        self.root.joinpath("明细.csv").write_text(
            "编号,金额,备注\n007,12,已支付\n", encoding="utf-8"
        )
        self.start_local_table()
        source = page.get_by_label("数据文件", exact=True)
        source.fill("缺失.csv")
        source.blur()
        self.click("读取文件列名")
        expect(page.get_by_role("alert")).to_contain_text("缺失.csv", timeout=60_000)
        source.fill("明细.csv")
        source.blur()
        self.page.locator("summary").get_by_text("选择列…").click()
        self.column("编号").click()
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("选列与改名")
        page.get_by_role("button", name="选列与改名").first.click()
        if not page.get_by_label("输入表", exact=True).is_visible():
            page.locator(".incoming > summary").click()
        page.get_by_label("输入表", exact=True).select_option("file.output")
        expect(self.column("备注")).to_be_visible()
        self.column("备注").click()
        output = page.get_by_label("输出列名 编号", exact=True)
        output.fill("id")
        output.blur()
        self.click("复制列「id」")
        self.click("复制列「id」")
        expect(output).to_have_count(3)
        expect(output.nth(1)).to_have_value("id (3)")
        expect(output.nth(2)).to_have_value("id (2)")
        self.column("编号").nth(1).click()
        expect(output).to_have_count(2)
        expect(output.nth(1)).to_have_value("id (2)")
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="id (2)")).to_be_visible(
            timeout=30_000
        )
        expect(self.result.get_by_role("cell", name="007", exact=True)).to_have_count(2)
        expect(self.result.get_by_role("columnheader", name="id")).to_have_count(2)
        expect(self.result.get_by_role("columnheader", name="备注")).to_have_count(0)
