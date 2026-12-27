"""项目草稿跨重启保存，旧页面、无效请求或损坏记录都不能覆盖已有内容。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from package.runtime.project_drafts import ProjectDrafts
from package.shared._error import GmlError
from package.shared.protocol.workflow import MAX_GRAPH_BYTES


EMPTY = {"schemaVersion": 1, "nodes": {}}


class ProjectDraftTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.drafts = ProjectDrafts(self.root)
        self.path = self.root / "drafts.sqlite"

    def test_restore_separate_canvases_without_running_them(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.File@1", "params": {"file": "未上传.csv"}},
                "fit": {"type": "table.Fit@1"},
            },
            "layout": {"raw": {"x": 42, "y": 12}},
            "groups": {"g": {"name": "训练", "x": 1, "y": 2, "members": ["fit"]}},
        }
        self.assertEqual(self.drafts.save("local", 0, graph), {"revision": 1})
        self.assertEqual(self.drafts.save("empty", 0, EMPTY), {"revision": 1})
        restored = ProjectDrafts(self.root)
        self.assertEqual(restored.load("local"), {"revision": 1, "graph": graph})
        self.assertEqual(restored.load("empty"), {"revision": 1, "graph": EMPTY})
        self.assertEqual(restored.load("sklearn"), {"revision": 0, "graph": None})
        self.assertEqual(restored.save("local", 1, EMPTY), {"revision": 2})
        self.assertEqual(self.drafts.load("local"), {"revision": 2, "graph": EMPTY})

    def test_two_pages_cannot_overwrite_each_other(self):
        barrier = Barrier(2)

        def save(text):
            graph = {**EMPTY, "comments": {"before": [text]}}
            barrier.wait(timeout=5)
            try:
                self.drafts.save("sklearn", 0, graph)
            except GmlError as exc:
                self.assertEqual(exc.code, "DRAFT_CONFLICT")
                self.assertEqual(exc.details, {"currentRevision": 1})
                return None
            return graph

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(save, ["# 第一页", "# 第二页"]))
        [winner] = [graph for graph in results if graph is not None]
        self.assertEqual(self.drafts.load("sklearn"), {"revision": 1, "graph": winner})

    def test_bad_requests_leave_the_saved_draft_unchanged(self):
        for workspace in ("../drafts", "other", [], None):
            with (
                self.subTest(workspace=workspace),
                self.assertRaises(GmlError) as caught,
            ):
                self.drafts.save(workspace, 0, EMPTY)
            self.assertEqual(caught.exception.code, "UNKNOWN_WORKSPACE")
            with self.assertRaises(GmlError):
                self.drafts.load(workspace)

        self.drafts.save("empty", 0, EMPTY)
        for revision in (True, -1, None, "1", 1.0):
            with self.subTest(revision=revision), self.assertRaises(GmlError) as caught:
                self.drafts.save("empty", revision, EMPTY)
            self.assertEqual(caught.exception.code, "INVALID_DRAFT_REVISION")

        for graph, code in (
            ({**EMPTY, "schemaVersion": 2}, "WORKFLOW_VERSION"),
            (
                {**EMPTY, "comments": {"before": ["#" * MAX_GRAPH_BYTES]}},
                "WORKFLOW_TOO_LARGE",
            ),
            (
                {
                    "schemaVersion": 1,
                    "nodes": {
                        "a": {"type": "table.Fit@1", "params": {"x": float("nan")}}
                    },
                },
                "JSON_UNSUPPORTED_VALUE",
            ),
        ):
            with self.subTest(code=code), self.assertRaises(GmlError) as caught:
                self.drafts.save("empty", 1, graph)
            self.assertEqual(caught.exception.code, code)
        self.assertEqual(self.drafts.load("empty"), {"revision": 1, "graph": EMPTY})

    def test_corrupt_or_newer_record_cannot_be_overwritten(self):
        self.drafts.save("local", 0, EMPTY)
        for raw in (
            "{",
            '{"schemaVersion":2,"nodes":{}}',
            '{"schemaVersion":1,"nodes":{},"nodes":{}}',
        ):
            with self.subTest(raw=raw), closing(sqlite3.connect(self.path)) as db:
                db.execute("UPDATE drafts SET graph = ?", (raw,))
                db.commit()
                with self.assertRaises(GmlError):
                    self.drafts.load("local")
                with self.assertRaises(GmlError):
                    self.drafts.save("local", 1, EMPTY)
                self.assertEqual(
                    db.execute("SELECT graph FROM drafts").fetchone(), (raw,)
                )

    def test_newer_database_cannot_be_overwritten(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA user_version = 2")
        before = self.path.read_bytes()
        with self.assertRaises(GmlError):
            ProjectDrafts(self.root)
        with self.assertRaises(GmlError):
            self.drafts.save("empty", 0, EMPTY)
        self.assertEqual(self.path.read_bytes(), before)

    def test_missing_or_damaged_database_cannot_be_reinitialized(self):
        self.path.unlink()
        with self.assertRaises(GmlError):
            self.drafts.save("local", 0, EMPTY)
        self.assertFalse(self.path.exists())
        for raw in (b"", b"invalid sqlite"):
            self.path.write_bytes(raw)
            with self.assertRaises(GmlError):
                ProjectDrafts(self.root)
            self.assertEqual(self.path.read_bytes(), raw)

    def test_links_are_rejected_before_opening_sqlite(self):
        other = self.root / "other.sqlite"
        self.path.rename(other)
        link = Path.symlink_to
        try:
            link(self.path, other)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # Windows 未授予创建符号链接的权限时，改用硬链接。
            link = Path.hardlink_to
            link(self.path, other)
        with self.assertRaises(GmlError):
            ProjectDrafts(self.root)
        with self.assertRaises(GmlError):
            self.drafts.save("local", 0, EMPTY)
        self.path.unlink()
        other.rename(self.path)
        journal = self.root / "drafts.sqlite-journal"
        other.write_bytes(b"unchanged")
        link(journal, other)
        with self.assertRaises(GmlError):
            self.drafts.load("local")
        self.assertEqual(other.read_bytes(), b"unchanged")
