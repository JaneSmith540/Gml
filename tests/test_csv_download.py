"""CSV 下载只使用当前运行的表，下载不需要预先配置导出目录。"""

from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from package.runtime.download import write_download
from package.shared._error import GmlError
from tests.test_runtime_server import ServerCase


class DownloadTests(unittest.TestCase):
    def test_write_table_and_reject_nested_columns(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        table = pl.DataFrame({"编号": ["007", "008"], "备注": ["带,逗号", "换\n行"]})
        response = write_download(table, root)
        self.assertEqual(list(response), ["file"])
        self.assertRegex(response["file"], r"^[0-9a-f]{32}\.csv$")
        self.assertEqual(
            (root / response["file"]).read_bytes(), table.write_csv().encode()
        )
        with self.assertRaises(GmlError) as caught:
            write_download(pl.DataFrame({"列表": [[1, 2]]}), root)
        self.assertEqual(caught.exception.code, "UNSUPPORTED_CSV_COLUMN")
        self.assertEqual([path.name for path in root.iterdir()], [response["file"]])


class DownloadServerTests(ServerCase):
    def test_download_preserves_current_run(self):
        raw = {"type": "dataset.File@1", "params": {"file": "data.csv"}}
        graph = {"schemaVersion": 1, "nodes": {"raw": raw}}
        target = {"workspace": "local", "target": "raw"}
        result = self.post("run", target | {"graph": graph})
        payload = target | {"runId": result["runId"], "table": "table"}

        # 改写源文件后仍应下载本次运行的全部 27 行。
        original = self.static.parent / "data.csv"
        original.write_text("x\n999\n", encoding="utf-8")
        connection = HTTPConnection(*self.address, timeout=60)
        self.addCleanup(connection.close)
        connection.request("POST", "/api/download", json.dumps(payload), self.headers)
        reply = connection.getresponse()
        self.assertEqual(reply.status, 200)
        self.assertEqual(reply.headers.get_content_type(), "text/csv")
        self.assertEqual(reply.headers.get_filename(), "data.csv")
        self.assertEqual(
            reply.read().decode().splitlines(), ["x", *map(str, range(27))]
        )
        page = self.post("page", target | {"runId": result["runId"], "offset": 25})
        self.assertEqual(page["preview"]["tables"][0]["rows"], [[25], [26]])
        for extra in ({"directory": "."}, {"file": "data.csv"}, {"table": "other"}):
            with self.subTest(extra=extra):
                self.post("download", payload | extra, 400)
        self.post("reset", {})
        expired = self.post("download", payload, 400)
        self.assertEqual(expired["error"]["code"], "RESULT_EXPIRED")
