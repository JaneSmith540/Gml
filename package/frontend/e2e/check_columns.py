"""按用户点击从真实上游读取列名，检查默认选项、手填和多选。"""

from playwright.sync_api import expect

from check_run import ServiceCase


class ColumnTests(ServiceCase):
    use_directory = True

    def field(self, label):
        return self.page.locator(".field").filter(
            has=self.page.get_by_label(label, exact=True)
        )

    def column(self, label, name):
        return self.field(label).get_by_role("button", name=name, exact=True)

    def read(self, count, action="运行上游，读取列名"):
        self.click(action)
        expect(self.page.get_by_text(f"已读取 {count} 列", exact=True)).to_be_visible(
            timeout=60_000
        )

    def test_read_connected_output_and_change_source(self):
        page = self.page
        targets = []
        page.on(
            "request",
            lambda request: targets.append(request.post_data_json["target"])
            if request.url.endswith("/api/columns")
            else None,
        )
        self.node("prep").click()
        target = page.get_by_label("目标列", exact=True)
        expect(target.locator("option:checked")).to_have_text("target（自动）")
        self.assertEqual(targets, [])
        self.read(5)
        target.select_option("target")
        expect(target).to_have_value("target")
        ignore = page.get_by_label("忽略的列", exact=True)
        first, second = "sepal width (cm)", "petal width (cm)"
        self.column("忽略的列", first).click()
        self.column("忽略的列", second).click()
        expect(ignore).to_have_value(f"{first}, {second}")
        self.column("忽略的列", first).click()
        expect(ignore).to_have_value(second)
        self.assertEqual(targets, ["split.first"])
        page.get_by_label("学习规则的数据", exact=True).select_option("split.second")
        expect(target.get_by_role("option", name=first, exact=True)).to_have_count(0)
        self.read(5)
        self.assertEqual(targets, ["split.first", "split.second"])
        expect(self.result).not_to_be_visible()
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("导出文件")
        page.get_by_role("button", name="导出文件").first.click()
        self.node("prep").click()
        page.get_by_label("学习规则的数据", exact=True).select_option("export.output")
        expect(page.get_by_text("读取列名不会执行导出", exact=False)).to_be_visible()
        self.assertEqual(targets, ["split.first", "split.second"])

    def test_prepared_target_and_manual_input(self):
        self.node("fit").click()
        self.read(4)
        target = self.page.get_by_label("目标列", exact=True)
        expect(target.locator("option:checked")).to_have_text("target（自动）")
        expect(self.field("忽略的列")).to_contain_text("请在上游")
        target.select_option(label="手填列名…")
        manual = self.page.get_by_label("手填目标列")
        manual.fill("手填列名")
        manual.blur()
        expect(target).to_have_value("手填列名")
        expect(self.field("目标列").get_by_role("alert")).to_be_visible()
        self.click("撤销")
        expect(target.locator("option:checked")).to_have_text("target（自动）")

    def test_column_defaults_follow_split(self):
        page = self.page
        self.node("split").click()
        target = page.get_by_label("目标列", exact=True)
        expect(target).to_have_value("target")
        self.read(5)
        target.select_option("")
        expect(target.locator("option:checked")).to_have_text("不指定目标列")
        page.get_by_label("预测任务", exact=True).select_option("regression")
        name = "sepal width (cm)"
        target.select_option(name)
        self.node("prep").click()
        expect(target.locator("option:checked")).to_have_text(name + "（自动）")
        self.read(5)
        expect(target.locator("option:checked")).to_have_text(name + "（自动）")
        target.select_option("target")
        target.select_option("")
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
        page.get_by_label("工作流起点").select_option("local")
        source = page.get_by_label("数据文件", exact=True)
        source.fill("缺失.csv")
        source.blur()
        self.click("读取文件列名")
        expect(page.get_by_role("alert")).to_contain_text("缺失.csv", timeout=60_000)
        source.fill("明细.csv")
        source.blur()
        self.read(3, "读取文件列名")
        self.column("按文本读取的列", "编号").click()
        self.click("添加拼图")
        page.get_by_placeholder("搜索拼图或功能").fill("选列与改名")
        page.get_by_role("button", name="选列与改名").first.click()
        page.get_by_label("输入表", exact=True).select_option("source.output")
        self.read(3)
        self.column("保留哪些列", "备注").click()
        output = page.get_by_label("输出列名 编号", exact=True)
        output.fill("id")
        output.blur()
        self.click("运行至此")
        expect(self.result.get_by_role("columnheader", name="id")).to_be_visible(
            timeout=30_000
        )
        expect(self.result.get_by_role("cell", name="007", exact=True)).to_be_visible()
        expect(self.result.get_by_role("columnheader", name="备注")).to_have_count(0)
