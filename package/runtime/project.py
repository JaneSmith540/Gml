"""本机项目只在启动时打开。浏览器不能更换目录或取得对象密钥。"""

from contextlib import ExitStack
from dataclasses import dataclass, field
import hmac
import os
from pathlib import Path
import secrets
from uuid import uuid4

from package.shared._error import project as checks

from .objects import ObjectStore
from .project_drafts import ProjectDrafts


def _folder(path):
    checks.check_path(path, folder=True)
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def _user_secret():
    # 密钥独立于项目。复制项目文件不能让别的用户信任其中的序列化对象。
    path = _folder(Path.home().resolve() / ".gml-user") / "objects.key"
    checks.check_path(path)
    if not path.exists():
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as stream:
            stream.write(secrets.token_bytes(32))
    with path.open("rb") as stream:
        secret = stream.read(33)
    checks.check_secret(secret)
    return secret


@dataclass(frozen=True)
class ObjectDirectory:
    root: Path
    key: bytes | None = field(default=None, repr=False)

    def open(self, workspace):
        key = (
            hmac.digest(self.key, workspace.encode(), "sha256")
            if self.key is not None
            else None
        )
        return ObjectStore(self.root / workspace, signing_key=key)


class Project:
    def __init__(self, directory: Path):
        self.name = directory.name or "本机项目"
        with checks.opening(), ExitStack() as startup:
            root = _folder(directory / ".gml")
            marker = root / "project.id"
            checks.check_path(marker)
            new = not marker.exists()
            checks.check_marker(new, root)
            self._marker = startup.enter_context(marker.open("x+b" if new else "r+b"))
            checks.lock(self._marker)
            if new:
                identity = uuid4().hex.encode()
                self._marker.write(identity)
                self._marker.flush()
            else:
                identity = self._marker.read(33)
                checks.check_identity(identity)
            ignore = root / ".gitignore"
            if not ignore.exists():
                checks.check_path(ignore)
                with ignore.open("x", encoding="utf-8") as stream:
                    stream.write("*\n")
            key = hmac.digest(_user_secret(), b"gml-project-v1/" + identity, "sha256")
            objects = _folder(root / "objects")
            for workspace in ("sklearn", "local", "empty"):
                _folder(objects / workspace)
            self.objects = ObjectDirectory(objects, key)
            self.uploads = _folder(root / "uploads")
            self.drafts = ProjectDrafts(root)
            startup.pop_all()

    def close(self):
        self._marker.close()
