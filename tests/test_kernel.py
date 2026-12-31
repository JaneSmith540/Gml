"""真实子进程中的结果复用、翻页和资源释放。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
import unittest

from package.runtime.kernel import LocalKernel
from package.shared._error import GmlError


class KernelTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name)
        self.directory.joinpath("样本.csv").write_text(
            "编号\n" + "".join(f"{i:03d}\n" for i in range(31)), encoding="utf-8"
        )
        self.kernel = LocalKernel(directory=root.name, output_directory=root.name)
        self.addCleanup(self.kernel.close)
        self.graph = {
            "schemaVersion": 1,
            "nodes": {
                "data": {
                    "type": "dataset.File@1",
                    "params": {"file": "样本.csv", "text_columns": "编号"},
                },
                "head": {"type": "table.FirstRows@1", "inputs": {"data": "data"}},
                "export": {"type": "table.Export@1", "inputs": {"data": "data"}},
            },
        }

    def execute(self, target="data", workspace="local"):
        return self.kernel.request(
            "run", {"graph": self.graph, "target": target, "workspace": workspace}
        )

    def hold_connection_briefly(self):
        # 模拟列名提示正在读取缓存，只占用内核连接。
        self.kernel._lock.acquire()
        release = Timer(0.03, self.kernel._lock.release)
        release.start()
        self.addCleanup(release.join)

    def test_run_waits_for_background_reads_but_never_queues_a_second_run(self):
        self.hold_connection_briefly()
        self.assertEqual(self.execute()["executed"], ["data"])
        # 已有操作正在等待连接时，第二次点击运行也不能进入队列。
        with self.kernel._commands:
            with self.assertRaises(GmlError) as error:
                self.execute()
            self.assertEqual(error.exception.code, "KERNEL_BUSY")
        self.assertEqual(self.execute()["reused"], ["data"])

    def test_result_and_object_requests_wait_for_column_hints(self):
        run = self.execute()
        ref = {"workspace": "local", "runId": run["runId"], "target": "data"}
        with self.subTest(action="page"):
            self.hold_connection_briefly()
            page = self.kernel.request("page", {**ref, "offset": 25})
            self.assertEqual(page["preview"]["tables"][0]["rows"][0], ["025"])
        with self.subTest(action="download"):
            self.hold_connection_briefly()
            result = self.kernel.request(
                "download", {**ref, "table": "table"}, transfer=str(self.directory)
            )
            rows = (self.directory / result["file"]).read_text("utf-8-sig").splitlines()
            self.assertEqual(len(rows), 32)
        with self.subTest(action="objects"):
            self.hold_connection_briefly()
            directory = self.kernel.request("objects", {"workspace": "local"})
            self.assertEqual(directory["objects"], run["objects"])

    def test_reuse_and_isolate_workspaces(self):
        first = self.execute()
        self.assertEqual(first["executed"], ["data"])
        self.assertEqual(first["preview"]["tables"][0]["rows"][0], ["000"])
        second = self.execute("head")
        self.assertEqual(second["reused"], ["data"])
        self.assertEqual(second["executed"], ["head"])
        separate = self.execute(workspace="empty")
        self.assertEqual(separate["reused"], [])
        self.assertEqual(separate["executed"], ["data"])
        with self.assertRaises(GmlError) as caught:
            self.kernel.request(
                "page", {"runId": first["runId"], "offset": 25, "workspace": "local"}
            )
        self.assertEqual(caught.exception.code, "RESULT_EXPIRED")

    def test_data_object_survives_reset_and_is_scoped_to_workspace(self):
        def directory(workspace):
            return self.kernel.request("objects", {"workspace": workspace})["objects"]

        self.assertEqual(directory("local"), [])
        self.assertIsNone(self.kernel._process)
        result = self.execute()
        [saved] = result["objects"]
        self.assertNotIn("payload", saved)
        self.assertEqual(saved["rows"], 31)
        self.assertEqual(directory("empty"), [])
        self.assertEqual(self.execute()["objects"], [saved])
        self.kernel.request(
            "rename-object",
            {"workspace": "local", "id": saved["family"], "name": "验证表"},
        )
        self.kernel.request(
            "rename-object",
            {"workspace": "local", "id": saved["id"], "name": "基准"},
        )
        [updated] = self.execute()["objects"]
        self.assertEqual(updated, {**saved, "name": "验证表", "alias": "基准"})
        self.kernel.request("reset", {})
        self.assertEqual(directory("local"), [updated])
        self.assertIsNone(self.kernel._process)

        # 模拟工作区中相同的文件名已经换成另一份表，镜像必须使用旧版本。
        (self.directory / "样本.csv").write_text("编号\n999\n", encoding="utf-8")
        self.graph["nodes"] = {
            "mirror": {"type": "object.Data@1", "params": {"object_id": saved["id"]}}
        }
        restored = self.execute("mirror")
        self.assertEqual(restored["preview"], result["preview"])
        self.assertEqual(restored["objects"], [updated])
        with self.assertRaises(GmlError) as caught:
            self.execute("mirror", workspace="empty")
        self.assertEqual(caught.exception.code, "OBJECT_UNAVAILABLE")
        with self.assertRaises(GmlError):
            self.kernel.request(
                "rename-object",
                {"workspace": "empty", "id": saved["id"], "name": "别的起点"},
            )
        self.assertEqual(directory("local"), [updated])
        self.kernel.close()
        self.assertEqual(directory("local"), [])

    def test_preview_version_and_query_full_column_without_replacing_run(self):
        run = self.execute("head")
        item = next(item for item in run["objects"] if item["source"] == "data")
        self.directory.joinpath("样本.csv").unlink()
        payload = {"workspace": "local", "id": item["id"], "kind": "data"}
        obj = self.kernel.request("object-preview", payload)
        self.assertEqual(obj["executed"], [])
        self.assertEqual(obj["objectId"], item["id"])
        self.assertEqual(len(obj["preview"]["tables"][0]["rows"]), 25)
        ref = {"workspace": "local", "target": item["id"], "runId": obj["runId"]}
        request = {**ref, "table": "table", "columns": ["编号"]}
        stats = self.kernel.request("column-stats", request)
        self.assertEqual(stats["columns"][0]["unique"], 31)
        for columns in ([], ["不存在"], ["编号"] * 26, "编号"):
            with self.assertRaises(GmlError):
                self.kernel.request("column-stats", {**request, "columns": columns})
        page = self.kernel.request("page", {**ref, "offset": 25})
        self.assertEqual(page["preview"]["tables"][0]["rows"][0], ["025"])
        current = self.kernel.request(
            "page",
            {
                "workspace": "local",
                "runId": run["runId"],
                "offset": 0,
            },
        )
        self.assertEqual(current["target"], "head")
        self.assertEqual(
            self.kernel.request("objects", {"workspace": "local"})["objects"],
            run["objects"],
        )
        with self.assertRaises(GmlError):
            self.kernel.request("object-preview", {**payload, "workspace": "empty"})

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_model_snapshot_keeps_only_its_own_existing_metrics(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "source": {"type": "dataset.Sklearn@1"},
                "fit": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "source"},
                    "params": {"target": "target", "algorithm": "tree", "max_depth": 2},
                },
                "report": {
                    "type": "table.Evaluate@1",
                    "inputs": {"data": "fit.predictions"},
                },
                "other": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "source"},
                    "params": {"target": "target", "algorithm": "tree", "max_depth": 3},
                },
            },
        }
        run = self.kernel.request("run-all", {"graph": graph})
        other = self.kernel.request(
            "page", {"runId": run["runId"], "target": "other", "offset": 0}
        )
        self.assertEqual(other["preview"]["model"]["evaluations"], [])
        self.assertNotIn("other.predictions", run["targets"])
        self.assertEqual(sum(item["kind"] == "model" for item in run["objects"]), 2)
        self.kernel.request("reset", {})
        for item in run["objects"]:
            if item["kind"] != "model":
                continue
            result = self.kernel.request(
                "object-preview", {"id": item["id"], "kind": "model"}
            )
            details = result["preview"]["model"]
            params = {p["name"]: p["value"] for p in details["parameters"]}
            self.assertEqual(params["max_depth"], 2 if item["source"] == "fit" else 3)
            self.assertEqual(len(details["importance"]), 4)
            self.assertEqual(bool(details["evaluations"]), item["source"] == "fit")
            self.assertEqual(result["executed"], [])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_importance_uses_only_this_run_or_explicit_saved_data(self):
        self.graph["nodes"] = {
            "source": {"type": "dataset.Sklearn@1"},
            "cut": {
                "type": "table.Split@1",
                "inputs": {"data": "source"},
                "params": {"target": "target"},
            },
            "prep": {
                "type": "table.Prepare@1",
                "inputs": {"data": "cut.first", "other": "cut.second"},
            },
            "fit": {
                "type": "table.Fit@1",
                "inputs": {"data": "prep"},
                "params": {"algorithm": "tree"},
            },
        }
        run = self.execute("fit.fitted")
        self.assertTrue(run["preview"]["model"]["hasValidation"])
        self.assertNotIn("fit.predictions", run["targets"])
        request = {
            "workspace": "local",
            "runId": run["runId"],
            "target": "fit.fitted",
            "metric": "accuracy",
            "repeats": 3,
            "seed": 42,
        }
        result = self.kernel.request("importance", request)
        self.assertEqual(result["rows"], 30)
        self.assertEqual(result["columns"], run["preview"]["columns"])
        self.assertEqual(len(result["values"]), len(result["std"]))
        page = self.kernel.request(
            "page",
            {"workspace": "local", "runId": run["runId"], "target": "fit", "offset": 0},
        )
        self.assertTrue(page["preview"]["model"]["hasValidation"])
        self.assertEqual(page["targets"], run["targets"])
        self.assertEqual(
            self.kernel.request("importance", {**request, "target": "fit"}), result
        )
        saved = {obj["output"]: obj["id"] for obj in run["objects"]}
        for patch, code in (
            ({"target": "source"}, "EXPECTED_MODEL"),
            ({"dataId": saved["fit.fitted"]}, "OBJECT_UNAVAILABLE"),
            ({"workspace": "empty"}, "RESULT_EXPIRED"),
        ):
            with self.subTest(patch=patch), self.assertRaises(GmlError) as caught:
                self.kernel.request("importance", {**request, **patch})
            self.assertEqual(caught.exception.code, code)

        # 重启后只有独立模型，必须显式选择数据版本，不能从其他运行借用验证表。
        self.kernel.request("reset", {})
        obj = self.kernel.request(
            "object-preview",
            {"workspace": "local", "kind": "model", "id": saved["fit.fitted"]},
        )
        self.assertFalse(obj["preview"]["model"]["hasValidation"])
        with self.assertRaises(GmlError) as caught:
            self.kernel.request("importance", request)
        self.assertEqual(caught.exception.code, "RESULT_EXPIRED")
        request.update(runId=obj["runId"], target=obj["target"])
        with self.assertRaises(GmlError) as caught:
            self.kernel.request("importance", request)
        self.assertEqual(caught.exception.code, "MISSING_VALIDATION")
        request["dataId"] = saved["cut.second"]
        self.assertEqual(self.kernel.request("importance", request), result)
        self.assertEqual(
            self.kernel.request("objects", {"workspace": "local"})["objects"],
            run["objects"],
        )

    def test_overview_object_covers_all_selected_columns_without_reloading_source(self):
        names = [f"价格{i}" for i in range(30)]
        self.directory.joinpath("宽表.csv").write_text(
            ",".join(names) + "\n" + ",".join(map(str, range(30))) + "\n",
            encoding="utf-8",
        )
        self.graph["nodes"]["data"]["params"] = {"file": "宽表.csv"}
        run = self.execute()
        self.directory.joinpath("宽表.csv").unlink()
        request = {
            "workspace": "local",
            "runId": run["runId"],
            "target": "data",
            "table": "table",
            "columns": names[::-1],
            "metrics": ["平均值", "唯一值数"],
        }
        for patch in (
            {"columns": []},
            {"columns": ["价格1"] * 2},
            {"metrics": []},
            {"metrics": ["未知"]},
            {"metrics": ["类型", "类型"]},
        ):
            with self.assertRaises(GmlError):
                self.kernel.request("profile-object", {**request, **patch})
        saved = self.kernel.request("profile-object", request)
        self.assertEqual(len(saved["objects"]), len(run["objects"]) + 1)
        self.kernel.request("reset", {})
        obj = self.kernel.request(
            "object-preview",
            {
                "workspace": "local",
                "id": saved["id"],
                "kind": "data",
            },
        )
        table = obj["preview"]["tables"][0]
        self.assertEqual(table["total"], 30)
        self.assertEqual(table["columns"], ["列名", "平均值", "唯一值数"])
        self.assertEqual(table["rows"][0], ["价格29", 29, 1])

    def test_read_next_page_does_not_write_twice(self):
        item = self.execute("export")
        self.assertTrue((self.directory / "data.csv").exists())
        page = self.kernel.request(
            "page", {"workspace": "local", "runId": item["runId"], "offset": 25}
        )
        self.assertEqual(page["runId"], item["runId"])
        self.assertEqual(
            page["preview"]["tables"][0]["rows"], [[f"{n:03d}"] for n in range(25, 31)]
        )
        with self.assertRaises(GmlError):
            self.execute("export")

    def test_run_all_shares_inputs_and_switches_results_without_writing(self):
        self.graph["nodes"]["tail"] = {
            "type": "table.FirstRows@1",
            "inputs": {"data": "export"},
        }
        run = self.kernel.request("run-all", {"graph": self.graph})
        self.assertCountEqual(run["executed"], self.graph["nodes"])
        self.assertCountEqual(run["targets"], self.graph["nodes"])
        self.assertTrue((self.directory / "data.csv").exists())
        for target in ("data", "export"):
            page = self.kernel.request(
                "page", {"runId": run["runId"], "offset": 25, "target": target}
            )
            self.assertEqual(page["target"], target)
            self.assertEqual(page["preview"]["tables"][0]["rows"][0], ["025"])
        with self.assertRaises(GmlError) as caught:
            self.kernel.request(
                "page", {"runId": run["runId"], "offset": 0, "target": "data.bad"}
            )
        self.assertEqual(caught.exception.code, "UNKNOWN_RESULT")
        self.assertEqual(
            self.execute("head", workspace="empty")["reused"], ["data", "head"]
        )

    def test_all_checks_every_branch_before_computing(self):
        self.graph["nodes"]["head"]["inputs"] = {}
        with self.assertRaises(GmlError) as caught:
            self.kernel.request("run-all", {"graph": self.graph})
        self.assertEqual(caught.exception.node_id, "head")
        self.assertFalse((self.directory / "data.csv").exists())
        self.assertEqual(self.execute()["target"], "data")

    def test_errors_and_restart(self):
        self.execute()
        self.graph["nodes"]["data"]["params"]["file"] = "其他.csv"
        with self.assertRaises(GmlError) as caught:
            self.execute("head")
        self.assertEqual(caught.exception.node_id, "data")
        self.assertEqual(caught.exception.code, "FILE_NOT_FOUND")
        self.graph["nodes"]["data"]["params"]["file"] = "样本.csv"
        self.assertEqual(self.execute()["reused"], ["data"])
        self.kernel.request("reset", {})
        self.assertEqual(self.execute()["executed"], ["data"])

    def test_read_columns_preserves_page_and_blocks_export_in_path(self):
        result = self.execute(workspace="empty")

        def columns(target):
            return self.kernel.request(
                "columns", {"graph": self.graph, "target": target}
            )

        self.assertEqual(columns("head"), {"columns": ["编号"], "numericColumns": []})
        page = self.kernel.request("page", {"runId": result["runId"], "offset": 25})
        self.assertEqual(page["target"], "data")
        self.assertEqual(page["preview"]["tables"][0]["rows"][0], ["025"])
        self.graph["nodes"]["head"]["inputs"]["data"] = "export"
        for target in ("export", "head"):
            with self.assertRaises(GmlError) as caught:
                columns(target)
            self.assertEqual(caught.exception.code, "COLUMN_SOURCE_EXPORT")
            self.assertEqual(caught.exception.node_id, "export")
        self.assertFalse((self.directory / "data.csv").exists())

    def test_timeout_releases_worker_for_the_next_request(self):
        self.kernel.timeout = 0
        with self.assertRaises(GmlError) as caught:
            self.execute()
        self.assertEqual(caught.exception.code, "KERNEL_TIMEOUT")
        self.kernel.timeout = 60
        self.assertEqual(self.execute()["executed"], ["data"])

    def test_reject_invalid_requests(self):
        for action, payload in [
            ("other", {}),
            ("page", {"workspace": "bad"}),
            ("run", {"directory": "."}),
        ]:
            with self.subTest(action=action), self.assertRaises(GmlError):
                self.kernel.request(action, payload)
