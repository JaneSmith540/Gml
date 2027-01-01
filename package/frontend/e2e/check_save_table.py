"""画布默认下载工件，指定目录后直接保存。"""

from zipfile import ZipFile

from playwright.sync_api import expect

from check_run import ServiceCase
from package.runtime.artifacts import load_data


class SaveTableTests(ServiceCase):
    def test_archive_includes_every_row_on_page_two(self):
        self.click("运行至此")
        expect(self.result).to_contain_text("1–25 / 150 行", timeout=60_000)
        self.click("下一页")
        expect(self.result).to_contain_text("26–50 / 150 行")
        with self.page.expect_download() as pending:
            self.click("更多预览操作")
            self.click("保存数据")
        self.assertTrue(pending.value.suggested_filename.endswith(".zip"))
        with ZipFile(pending.value.path()) as archive:
            for name in ("metadata.json", "data.parquet"):
                (self.root / name).write_bytes(archive.read(name))
        self.assertEqual(load_data(self.root).shape, (150, 5))
        expect(self.result).to_contain_text("26–50 / 150 行")


class SaveSliceTests(ServiceCase):
    use_output = True

    def test_store_active_slice(self):
        self.node("split").click()
        self.click("运行至此")
        expect(self.result).to_contain_text("120 行", timeout=60_000)
        self.result.get_by_label("预览表").select_option("second")
        self.click("更多预览操作")
        self.click("保存数据")
        expect(self.result).to_contain_text("data.parquet")
        (folder,) = self.root.iterdir()
        self.assertEqual(load_data(folder).height, 30)
