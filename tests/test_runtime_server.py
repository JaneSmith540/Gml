"""用临时工作流验证本机服务的访问边界、分页和内核重置。"""

from http.client import HTTPConnection
from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock
from urllib.parse import quote

from package.runtime.server import create_server
from package.shared._error.http import responding


class ResponseTests(unittest.TestCase):
    def test_closed_browser_does_not_trigger_a_second_response(self):
        send = Mock()
        with responding(send):
            raise ConnectionAbortedError()
        send.assert_not_called()

        # 客户端断开和本机文件读写失败需要分别处理。
        with responding(send):
            raise OSError()
        status, response = send.call_args.args
        self.assertEqual(status, 500)
        self.assertEqual(response["error"]["code"], "IO_FAILED")


class ServerCase(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.directory_name = root.name
        static = root / "dist"
        (static / "assets").mkdir(parents=True)
        (static / "index.html").write_text(
            "<html><head></head></html>", encoding="utf-8"
        )
        (static / "assets/demo.js").write_bytes(b"export {}")
        (static / "mark.svg").write_bytes(b"<svg/>")
        (static / "private.txt").write_bytes(b"private")
        (root / "data.csv").write_text(
            "x\n" + "\n".join(map(str, range(27))), encoding="utf-8"
        )

        self.static = static
        self.start(root)

    def start(self, directory):
        server = create_server(port=0, directory=directory, static=self.static)
        self.server = server
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        self.address = server.server_address
        self.assertEqual(self.address[0], "127.0.0.1")
        status, html = self.request("/?template=local")
        self.assertEqual(status, 200)
        token = re.search(r'<meta name="gml-token" content="([^"]+)"', html.decode())
        self.assertIsNotNone(token)
        self.headers = {
            "Origin": f"http://127.0.0.1:{self.address[1]}",
            "Content-Type": "application/json",
            "X-GML-Token": token[1],
        }

    def request(self, path, body=None, headers=None):
        client = HTTPConnection(*self.address, timeout=60)
        try:
            client.request("GET" if body is None else "POST", path, body, headers or {})
            response = client.getresponse()
            return response.status, response.read()
        finally:
            client.close()

    def post(self, action, payload, expected=200):
        status, body = self.request("/api/" + action, json.dumps(payload), self.headers)
        self.assertEqual(status, expected, body)
        return json.loads(body)


class RuntimeServerTests(ServerCase):
    def test_only_public_assets_are_served(self):
        self.assertEqual(self.request("/assets/demo.js"), (200, b"export {}"))
        self.assertEqual(self.request("/mark.svg"), (200, b"<svg/>"))
        for path in (
            "/private.txt",
            "/data.csv",
            "/../data.csv",
            "/assets/../private.txt",
        ):
            with self.subTest(path=path):
                self.assertIn(self.request(path)[0], (400, 403, 404))

    def test_reject_wrong_host_origin_or_token(self):
        for field, value in (
            ("Host", "elsewhere.test"),
            ("Origin", "https://elsewhere.test"),
            ("X-GML-Token", "invalid"),
        ):
            with self.subTest(field=field):
                status, _ = self.request(
                    "/api/reset", b"{}", self.headers | {field: value}
                )
                self.assertEqual(status, 403)

    def test_invalid_json_is_a_bad_request(self):
        status, body = self.request("/api/run", b"{", self.headers)
        self.assertEqual(status, 400)
        self.assertTrue(json.loads(body)["error"]["message"])

    def upload(self, name, content, expected=200):
        headers = self.headers | {
            "Content-Type": "application/octet-stream",
            "X-GML-File": quote(name, safe=""),
        }
        status, body = self.request("/api/file", content, headers)
        self.assertEqual(status, expected, body)
        return json.loads(body)

    def test_upload_disabled_with_data_directory(self):
        error = self.upload("data.csv", b"x\n123", 400)["error"]
        self.assertEqual(error["code"], "UPLOAD_DISABLED")

    def test_upload_keeps_independent_tables_across_reset(self):
        self.start(None)
        self.upload("../table.csv", b"x\n1", 400)
        self.upload("empty.csv", b"", 400)
        files = [self.upload("样本.csv", f"x\n{i}".encode())["file"] for i in (1, 2)]
        self.assertNotEqual(*files)
        for value, name in enumerate(files, 1):
            node = {"type": "dataset.File@1", "params": {"file": name}}
            graph = {"schemaVersion": 1, "nodes": {"raw": node}}
            result = self.post(
                "run", {"workspace": "local", "target": "raw", "graph": graph}
            )
            self.assertEqual(result["preview"]["tables"][0]["rows"], [[value]])
            self.post("reset", {})

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_importance_requires_labeled_data_and_does_not_reload_files(self):
        root = self.static.parent
        train = root / "训练.csv"
        train.write_text("x,y\n1,2\n2,4\n3,6\n4,8\n", encoding="utf-8")
        valid = root / "验证.csv"
        valid.write_text("x\n5\n6\n7\n", encoding="utf-8")
        fit = {
            "type": "table.Fit@1",
            "inputs": {"data": "train"},
            "params": {"target": "y", "task": "regression", "algorithm": "tree"},
        }
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "train": {"type": "dataset.File@1", "params": {"file": train.name}},
                "valid": {"type": "dataset.File@1", "params": {"file": valid.name}},
                "fit": fit,
            },
        }
        run = {"target": "fit", "graph": graph}
        request = {"target": "fit", "metric": "mae", "seed": 42, "repeats": 3}
        first = self.post("run", run)
        self.assertFalse(first["preview"]["model"]["hasValidation"])
        request["runId"] = first["runId"]
        error = self.post("importance", request, 400)["error"]
        self.assertEqual(error["code"], "MISSING_VALIDATION")

        fit["inputs"]["other"] = "valid"
        unlabeled = self.post("run", run)
        self.assertFalse(unlabeled["preview"]["model"]["hasValidation"])
        valid.write_text("x,y\n5,10\n6,12\n7,14\n", encoding="utf-8")
        second = self.post("run", run)
        self.assertTrue(second["preview"]["model"]["hasValidation"])
        train.unlink()
        valid.unlink()
        error = self.post("importance", request, 400)["error"]
        self.assertEqual(error["code"], "RESULT_EXPIRED")
        request["runId"] = second["runId"]
        result = self.post("importance", request)
        self.assertEqual(result["columns"], ["x"])
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["metric"], "mae")
        self.assertEqual(result["baseline"], 4.0)
        self.assertEqual(result["values"], [0.0])
        self.assertEqual(result["std"], [0.0])

    def test_run_page_and_reset(self):
        node = {"type": "dataset.File@1", "params": {"file": "data.csv"}}
        graph = {"schemaVersion": 1, "nodes": {"raw": node}}
        payload = {"workspace": "local", "target": "raw", "graph": graph}
        result = self.post("run", payload)
        self.assertEqual(result["target"], "raw")
        table = result["preview"]["tables"][0]
        self.assertEqual((table["total"], len(table["rows"])), (27, 25))
        page = {"workspace": "local", "runId": result["runId"], "offset": 25}
        next_page = self.post("page", page)
        self.assertEqual(next_page["preview"]["tables"][0]["rows"], [[25], [26]])

        node["params"]["file"] = "missing.csv"
        error = self.post("run", payload, 400)["error"]
        self.assertEqual((error["nodeId"], error["code"]), ("raw", "FILE_NOT_FOUND"))
        self.assertIn("missing.csv", error["message"])
        self.assertNotIn(self.directory_name, error["message"])
        self.post("reset", {})
        expired = self.post("page", page, 400)
        self.assertEqual(expired["error"]["code"], "RESULT_EXPIRED")
