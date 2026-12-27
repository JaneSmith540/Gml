"""按工作流起点保存项目草稿，不加载数据或执行拼图。"""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

from package.shared._error import json as json_errors
from package.shared._error import project_drafts as errors
from package.shared._error.storage import check_files
from package.shared.protocol.workflow import (
    MAX_GRAPH_BYTES,
    check_graph_size,
    decode,
    validate_graph,
)


def _validate(graph):
    check_graph_size(graph)
    validate_graph(graph, draft=True)


def _read(db, workspace):
    row = db.execute(
        "SELECT revision, graph FROM drafts WHERE workspace = ?", (workspace,)
    ).fetchone()
    if row is None:
        return {"revision": 0, "graph": None}
    revision, raw = row
    with errors.reading(workspace, revision, raw):
        graph = decode(raw)
        _validate(graph)
    return {"revision": revision, "graph": graph}


class ProjectDrafts:
    """每次保存都要提供上次读到的修订号。三个工作流起点分别计数。"""

    def __init__(self, root: Path):
        self._path = root / "drafts.sqlite"
        with self._open(initialize=True) as db:
            errors.check_integrity(db)

    @contextmanager
    def _open(self, *, initialize=False, write=False):
        with errors.storage():
            check_files(self._path, "PROJECT_DRAFT_ERROR", "草稿")
            create = not self._path.exists()
            if create and not initialize:
                errors.missing_file()
            with closing(sqlite3.connect(self._path)) as db, db:
                db.execute("PRAGMA trusted_schema = OFF")
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 2 * MAX_GRAPH_BYTES)
                # 先取得写锁，再核对原文和修订号，避免两个页面同时通过检查。
                db.execute("BEGIN IMMEDIATE" if write or create else "BEGIN")
                if create:
                    db.execute("""
                        CREATE TABLE drafts (
                            workspace TEXT PRIMARY KEY,
                            revision INTEGER NOT NULL,
                            graph TEXT NOT NULL
                        )
                    """)
                    db.execute("PRAGMA user_version = 1")
                errors.check_database(db)
                yield db

    def load(self, workspace: str) -> dict:
        errors.check_workspace(workspace)
        with self._open() as db:
            return _read(db, workspace)

    def save(self, workspace: str, revision: int, graph: dict) -> dict:
        errors.check_workspace(workspace)
        errors.check_revision(revision)
        _validate(graph)
        with json_errors.encoding():
            raw = json.dumps(
                graph, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
        with self._open(write=True) as db:
            # 即使修订号相符，也要确认旧草稿可读，防止用空画布覆盖损坏的草稿。
            current = _read(db, workspace)
            errors.check_conflict(revision, current["revision"])
            db.execute(
                """
                INSERT INTO drafts (workspace, revision, graph) VALUES (?, ?, ?)
                ON CONFLICT (workspace) DO UPDATE SET
                    revision = excluded.revision, graph = excluded.graph
                """,
                (workspace, revision + 1, raw),
            )
        return {"revision": revision + 1}
