"""每次保存生成一个独立目录，全部写完后才交给调用方。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from package.shared._error import artifacts as checks
from package.shared._error.export import output_root
from package.shared.preprocessing import Prepared
from package.shared.training import Fitted

from .model import write_model


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def save_artifacts(value: Fitted | Prepared, *, directory) -> Path:
    """保存当前模型或预处理器，返回新建的工件目录。"""
    checks.check_value(value)
    root = output_root(directory, field="directory")
    result = root / f"gml-{uuid4().hex}"
    with checks.saving(), TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / "files"
        folder.mkdir()
        metadata = write_model(folder, value)
        metadata["kind"] = type(value).__name__
        metadata["files"] = sorted(path.name for path in folder.iterdir())
        _write_json(folder / "metadata.json", metadata)
        folder.rename(result)
    return result
