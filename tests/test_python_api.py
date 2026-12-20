"""通过本机服务转换 Python 草稿，核对画布信息和错误位置。"""

import json
from unittest.mock import patch

from tests.test_runtime_server import ServerCase


class PythonApiTests(ServerCase):
    def test_round_trip_without_reading_data_or_starting_kernel(self):
        node = {"type": "dataset.File@1", "params": {"file": "未选择.csv"}}
        graph = {"schemaVersion": 1, "nodes": {"source": node}}
        with patch("package.shared._error.files.open_table") as open_table:
            source = self.post("python/generate", {"graph": graph})["source"]
            self.assertIn("ml.read_table", source)
            self.assertEqual(
                self.post("python/parse", {"source": source})["graph"], graph
            )
            base = {
                **graph,
                "nodes": {"source": {**node, "name": "样本表"}},
                "layout": {"source": {"x": 12, "y": 34}},
            }
            changed = source.replace("未选择.csv", "新表.csv")
            result = self.post("python/parse", {"source": changed, "base": base})[
                "graph"
            ]
            open_table.assert_not_called()
        self.assertIsNone(self.server.kernel._process)
        self.assertEqual(result["layout"], base["layout"])
        self.assertEqual(result["nodes"]["source"]["name"], "样本表")
        self.assertEqual(result["nodes"]["source"]["params"]["file"], "新表.csv")

    def test_parse_error_reports_source_line(self):
        source = "from package.runtime import steps as ml\n\nsource = ml.read_table("
        error = self.post("python/parse", {"source": source}, 400)["error"]
        self.assertEqual(error["field"], "source")
        self.assertEqual(error["details"]["line"], 3)
        self.assertIn("第 3 行", error["message"])

    def test_reject_unknown_fields_and_missing_token(self):
        headers = self.headers.copy()
        del headers["X-GML-Token"]
        for action, payload in (
            ("python/generate", {"graph": {"schemaVersion": 1, "nodes": {}}}),
            ("python/parse", {"source": "from package.runtime import steps as ml"}),
        ):
            with self.subTest(action=action):
                error = self.post(action, {**payload, "extra": True}, 400)["error"]
                self.assertEqual(error["code"], "UNKNOWN_FIELDS")
                self.assertIn("extra", error["message"])
                status, body = self.request(
                    "/api/" + action, json.dumps(payload), headers
                )
                self.assertEqual(status, 403)
                self.assertEqual(json.loads(body)["error"]["code"], "FORBIDDEN")
