"""从解压目录启动工作台，验证已构建的画布、内核和运行包导出。"""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright


def check(root):
    # 确保当前进程和内核子进程优先导入压缩包中的代码。
    sys.path.insert(0, str(root))
    os.environ.pop("GML_PIECES_DIR", None)
    from package.runtime import server
    from package.shared.protocol.workflow import decode, validate_graph

    if not Path(server.__file__).resolve().is_relative_to(root):
        raise RuntimeError("请从工作台压缩包中加载服务。")
    for name in (
        "iris-classifier",
        "quantile-regression",
        "multilabel-classification",
        "multioutput-regression",
        "time-series-forecasting",
    ):
        validate_graph(decode((root / "examples" / f"{name}.gml.json").read_bytes()))
    with server.create_server(port=0) as app, sync_playwright() as playwright:
        thread = Thread(target=app.serve_forever, daemon=True)
        thread.start()
        try:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(service_workers="block")
            page.goto(f"http://{app.address}/")
            page.get_by_role("button", name="运行至此", exact=True).click()
            result = page.get_by_role("region", name="运行结果")
            expect(result).to_contain_text("1–25 / 150 行", timeout=60_000)
            with page.expect_download() as saved:
                page.get_by_role("button", name="导出", exact=True).click()
                page.get_by_role("menuitem", name="运行包（ZIP）").click()
            with ZipFile(saved.value.path()) as bundle:
                if "run.py" not in bundle.namelist() or bundle.testzip():
                    raise RuntimeError("请检查导出的工作流运行包。")
            page.get_by_role("button", name="添加拼图", exact=True).click()
            page.get_by_role("button", name="自定义拼图", exact=True).click()
            expect(page.get_by_role("dialog", name="自定义拼图")).to_be_visible()
            browser.close()
        finally:
            app.shutdown()
            thread.join()


if __name__ == "__main__":
    package_file = Path(__file__).resolve().parents[1] / "dist/gml-workbench.zip"
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        with ZipFile(package_file) as archive:
            archive.extractall(root)
        check(root)
    print("工作台解压验证通过。")
