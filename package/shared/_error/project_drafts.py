"""检查项目草稿的保存位置、格式和修订号。"""

from contextlib import contextmanager
import sqlite3

from .base import GmlError


def check_workspace(workspace):
    if workspace not in ("local", "sklearn", "empty"):
        raise GmlError("UNKNOWN_WORKSPACE", "请重新选择工作流起点。", field="workspace")


def check_revision(revision):
    if type(revision) is not int or not 0 <= revision < 2**53 - 1:
        raise GmlError(
            "INVALID_DRAFT_REVISION",
            "草稿的修订号无效，请重新打开工作流后再保存。",
            field="revision",
        )


def check_conflict(revision, current):
    if revision != current:
        raise GmlError(
            "DRAFT_CONFLICT",
            "其他页面已保存这份草稿。请先保留当前修改，再重新打开工作流。",
            field="revision",
            details={"currentRevision": current},
        )


def missing_file():
    raise GmlError(
        "PROJECT_DRAFT_ERROR",
        "项目的草稿库已移走，请将 drafts.sqlite 放回 .gml 目录。",
    )


def check_integrity(db):
    if db.execute("PRAGMA quick_check(1)").fetchone() != ("ok",):
        raise GmlError("PROJECT_DRAFT_ERROR", "项目的草稿库已损坏，请从备份恢复。")


def check_database(db):
    version = db.execute("PRAGMA user_version").fetchone()[0]
    schema = db.execute(
        "SELECT type, name FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
    ).fetchall()
    if version != 1 or schema != [("table", "drafts")]:
        raise GmlError(
            "PROJECT_DRAFT_ERROR",
            "项目的草稿库格式不兼容。请使用保存项目时的 GML 版本，或从备份恢复。",
        )


@contextmanager
def reading(workspace, revision, raw):
    try:
        if type(revision) is not int or not 1 <= revision <= 2**53 - 1:
            raise ValueError("草稿修订号无效")
        if not isinstance(raw, str):
            raise ValueError("草稿内容应为 JSON 文本")
        yield
    except ValueError as exc:
        raise GmlError(
            "PROJECT_DRAFT_ERROR",
            f"无法读取 {workspace} 的草稿。请使用保存项目时的 GML 版本，或从备份恢复。",
        ) from exc


@contextmanager
def storage():
    try:
        yield
    except (OSError, sqlite3.Error) as exc:
        raise GmlError(
            "PROJECT_DRAFT_ERROR",
            "无法读写项目草稿，请检查 .gml 目录的权限、可用空间和草稿库是否完好。",
        ) from exc
