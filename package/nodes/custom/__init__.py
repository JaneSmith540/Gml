"""按运行环境隔离自定义拼图。工作流只能引用已加载的类型和版本。"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import os
from pathlib import Path

from package.shared._error.custom import reading, require
from .definition import definition
from .execute import Piece

_active = ContextVar("pieces", default=None)


def load_pieces(directory: Path | None) -> dict[str, Piece]:
    if directory is None:
        return {}
    root = Path(directory)
    require(root.is_dir(), "请指定一个可读取的自定义拼图目录。")
    pieces = {}
    for path in sorted(root.glob("*.py")):
        if path.name.startswith(("_", ".")) or path.is_symlink() or not path.is_file():
            continue
        with reading(path.name):
            source = path.read_text("utf-8-sig")
            kind, spec, requirements = definition(source)
            require(kind not in pieces, f"「{kind}」重复。请使用不同的版本号。")
            pieces[kind] = Piece(kind, spec, requirements, source)
    return pieces


@contextmanager
def use_pieces(pieces):
    token = _active.set(pieces)
    try:
        yield
    finally:
        _active.reset(token)


@lru_cache(maxsize=1)
def _from_directory(path):
    return load_pieces(Path(path))


def current_pieces() -> dict[str, Piece]:
    pieces = _active.get()
    if pieces is not None:
        return pieces
    path = os.environ.get("GML_PIECES_DIR")
    return _from_directory(path) if path else {}
