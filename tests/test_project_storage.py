"""关闭并重开工作台，核对项目内的对象版本、镜像、上传表和画布草稿。"""

from contextlib import contextmanager
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from package.runtime.python_view import parse_python
from package.runtime.server import create_server
from package.shared._error import GmlError
from tests.test_runtime_server import ServerCase


class ProjectStorageTests(ServerCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        home = self.root / "用户"
        home.mkdir()
        self.home = self.enterContext(
            patch("package.runtime.project.Path.home", return_value=home)
        )
        self.static = self.root / "dist"
        self.static.mkdir()
        (self.static / "index.html").write_text("<head></head>", encoding="utf-8")

    @contextmanager
    def project(self, name="项目甲"):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        with create_server(project_directory=directory, static=self.static) as server:
            self.address = server.server_address
            self.headers = {
                "Origin": "http://" + server.address,
                "Content-Type": "application/json",
                "X-GML-Token": server.token,
            }
            thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                yield server.kernel
            finally:
                server.shutdown()
                thread.join(5)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_model_mirrors_predict_after_reopen_and_retraining_keeps_v1(self):
        graph = parse_python(
            """from package.runtime import steps as ml
raw = ml.sklearn_dataset(dataset="load_iris")
fit = ml.fit_table(raw, algorithm="tree", max_depth=2)
pred = ml.infer_table(data=raw, model=fit.fitted)
"""
        )
        workspace = {"workspace": "sklearn"}
        train = {**workspace, "target": "pred", "graph": graph}
        with self.project() as kernel:
            result = kernel.request("run", train)
            items = {item["output"]: item for item in result["objects"]}
            data, model = items["raw"], items["fit.fitted"]
            for key, name in ((model["family"], "鸢尾花分类器"), (model["id"], "基准")):
                kernel.request("rename-object", {**workspace, "id": key, "name": name})

        with self.project() as kernel:
            before = kernel.request("objects", workspace)["objects"]
            original = {**model, "name": "鸢尾花分类器", "alias": "基准", "version": 1}
            self.assertIn(original, before)
            self.assertIn(data, before)
            self.assertIsNone(kernel._process)

            # 新画布只有两个镜像和预测拼图，没有训练步骤和原始数据源。
            mirrors = parse_python(
                f"""from package.runtime import steps as ml
table = ml.data_object(object_id="{data["id"]}")
model = ml.model_object(object_id="{model["id"]}")
pred = ml.infer_table(data=table, model=model)
"""
            )
            restored = kernel.request("run", {**train, "graph": mirrors})
            self.assertCountEqual(restored["executed"], ["table", "model", "pred"])
            self.assertEqual(restored["preview"], result["preview"])

            graph["nodes"]["fit"]["params"]["max_depth"] = 4
            after = kernel.request("run", train)["objects"]
            old, new = [item for item in after if item["kind"] == "model"]
            self.assertEqual(old, original)
            self.assertEqual((new["family"], new["version"]), (old["family"], 2))
            self.assertNotEqual(new["id"], old["id"])
            self.assertNotIn("alias", new)

    def test_uploaded_table_and_draft_survive_restart_and_projects_are_isolated(self):
        workspace = {"workspace": "local"}
        with self.project():
            headers = self.headers | {
                "Content-Type": "application/octet-stream",
                "X-GML-File": "data.csv",
            }
            status, body = self.request("/api/file", b"x\n42\n", headers)
            self.assertEqual(status, 200, body)
            node = {
                "type": "dataset.File@1",
                "params": {"file": json.loads(body)["file"]},
            }
            graph = {"schemaVersion": 1, "nodes": {"raw": node}}
            save = {**workspace, "revision": 0, "graph": graph}
            self.assertEqual(self.post("project/save", save), {"revision": 1})

        with self.project() as kernel:
            stale = {**save, "graph": {"schemaVersion": 1, "nodes": {}}}
            conflict = self.post("project/save", stale, 409)["error"]
            self.assertEqual(conflict["code"], "DRAFT_CONFLICT")
            self.assertEqual(conflict["details"]["currentRevision"], 1)
            draft = self.post("project/load", workspace)
            self.assertEqual(draft, {"revision": 1, "graph": graph})
            self.assertIsNone(kernel._process)
            result = self.post(
                "run", {**workspace, "graph": draft["graph"], "target": "raw"}
            )
            self.assertEqual(result["preview"]["tables"][0]["rows"], [[42]])
            [table] = result["objects"]
            mirror = {"type": "object.Data@1", "params": {"object_id": table["id"]}}
            graph = {"schemaVersion": 1, "nodes": {"raw": mirror}}
            self.check_isolated(kernel, "empty", graph)
        with self.project("项目乙") as kernel:
            self.check_isolated(kernel, "local", graph)

        # 同一个项目换成本机另一位用户，仍可看目录，但不能直接加载原用户的对象。
        self.home.return_value = self.root / "另一位用户"
        self.home.return_value.mkdir()
        with self.project() as kernel:
            self.assertEqual(kernel.request("objects", workspace)["objects"], [table])
            with self.assertRaises(GmlError) as error:
                kernel.request("run", {**workspace, "target": "raw", "graph": graph})
            self.assertEqual(error.exception.code, "OBJECT_INTEGRITY_FAILED")

    def check_isolated(self, kernel, workspace, graph):
        params = {"workspace": workspace}
        self.assertEqual(
            self.post("project/load", params), {"revision": 0, "graph": None}
        )
        self.assertEqual(kernel.request("objects", params)["objects"], [])
        with self.assertRaises(GmlError) as error:
            kernel.request("run", {**params, "target": "raw", "graph": graph})
        self.assertEqual(error.exception.code, "OBJECT_UNAVAILABLE")

    def test_project_is_exclusive_and_a_failed_start_releases_its_lock(self):
        directory = self.root / "项目甲"
        with self.project():
            with self.assertRaises(GmlError) as busy:
                create_server(project_directory=directory, static=self.static)
            self.assertEqual(busy.exception.code, "PROJECT_BUSY")

        with self.assertRaises(GmlError) as failed:
            create_server(project_directory=directory, static=self.root)
        self.assertEqual(failed.exception.code, "MISSING_CANVAS")
        with self.project():
            self.assertEqual(
                self.post("objects", {"workspace": "local"})["objects"], []
            )

    def test_do_not_replace_missing_or_damaged_project_identity(self):
        with self.project():
            pass
        root = self.root / "项目甲" / ".gml"
        marker = root / "project.id"
        for content in (b"", b"invalid", None):
            if content is None:
                marker.unlink()
            else:
                marker.write_bytes(content)
            with self.assertRaises(GmlError) as error:
                create_server(project_directory=root.parent, static=self.static)
            self.assertEqual(error.exception.code, "INVALID_PROJECT")
            self.assertEqual(marker.read_bytes() if marker.exists() else None, content)

    def test_private_paths_cannot_redirect_to_other_files(self):
        directory = self.root / "项目甲"
        with self.project():
            pass
        storage = directory / ".gml"
        self.assertEqual((storage / ".gitignore").read_text().strip(), "*")
        external = self.root / "原文件"
        external.write_bytes(b"x" * 32)
        (storage / "project.id").unlink()
        (storage / "project.id").hardlink_to(external)
        with self.assertRaises(GmlError) as error:
            create_server(project_directory=directory, static=self.static)
        self.assertEqual(error.exception.code, "INVALID_PROJECT_PATH")
        self.assertEqual(external.read_bytes(), b"x" * 32)

    def test_temporary_mode_has_no_project_storage(self):
        self.start(None)
        for action in ("project/load", "project/save"):
            error = self.post(action, {"workspace": "empty"}, 400)["error"]
            self.assertEqual(error["code"], "NO_PROJECT")
        self.assertEqual(list(self.home.return_value.iterdir()), [])

    def test_project_routes_require_token_and_reject_arbitrary_paths(self):
        load = {"workspace": "empty"}
        save = {**load, "revision": 0, "graph": {"schemaVersion": 1, "nodes": {}}}
        with self.project():
            headers = self.headers.copy()
            del headers["X-GML-Token"]
            for action, payload in (("project/load", load), ("project/save", save)):
                with self.subTest(action=action):
                    status, _ = self.request(
                        "/api/" + action, json.dumps(payload), headers
                    )
                    self.assertEqual(status, 403)
                    response = self.post(action, {**payload, "path": "../项目乙"}, 400)
                    self.assertEqual(response["error"]["code"], "UNKNOWN_FIELDS")
            self.assertEqual(
                self.post("project/load", load), {"revision": 0, "graph": None}
            )
