"""用临时工作流验证本机服务的访问边界、分页和内核重置。"""

import errno
from http.client import HTTPConnection
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.parse import quote

from package.runtime import __main__ as cli
from package.runtime.server import create_server


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.create = self.enterContext(patch.object(cli, "create_server"))
        self.open = self.enterContext(patch.object(cli.webbrowser, "open"))
        self.enterContext(patch("sys.stdout"))

    def test_default_launch_keeps_the_browser_closed(self):
        with patch("sys.argv", ["gml"]):
            cli.main()
        self.assertEqual(self.create.call_args.kwargs["port"], 8769)
        self.open.assert_not_called()

    def test_open_uses_bound_address_and_keeps_serving_without_browser(self):
        server = self.create.return_value.__enter__.return_value
        server.address = "127.0.0.1:54321"
        self.create.side_effect = [
            OSError(errno.EADDRINUSE, "端口已占用"),
            self.create.return_value,
        ]
        self.open.return_value = False
        with patch("sys.argv", ["gml", "--open"]):
            cli.main()
        self.assertEqual(
            [c.kwargs["port"] for c in self.create.call_args_list], [8769, 0]
        )
        self.open.assert_called_once_with("http://127.0.0.1:54321/")
        server.serve_forever.assert_called_once()

    def test_busy_explicit_port_does_not_open_another_service(self):
        self.create.side_effect = OSError(errno.EADDRINUSE, "端口已占用")
        with (
            patch("sys.argv", ["gml", "--open", "--port", "8769"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            cli.main()
        self.create.assert_called_once()
        self.open.assert_not_called()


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
    def test_second_server_cannot_share_the_same_port(self):
        with self.assertRaises(OSError):
            with create_server(port=self.address[1], static=self.static):
                self.fail("两个工作台不能使用同一地址。")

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
