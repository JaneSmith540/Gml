"""公共存储只管理文件目录和清单，不参与预测和评估。"""

from collections.abc import Callable
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from package.shared._error import artifacts as checks
from package.shared._error.export import output_root


def write_json(path: Path, value: dict):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict:
    content = json.loads(path.read_text(encoding="utf-8"))
    checks.require_mapping(content, path.name)
    return content


def store(directory, kind: str, write: Callable[[Path], dict]) -> Path:
    """写入成功后一次性发布整个目录。结果文件清单不包含清单本身。"""
    root = output_root(directory, field="directory")
    result = root / f"gml-{uuid4().hex}"
    with checks.saving(), TemporaryDirectory(dir=root) as staging:
        folder = Path(staging) / "files"
        folder.mkdir()
        metadata = write(folder)
        metadata["kind"] = kind
        metadata["files"] = sorted(path.name for path in folder.iterdir())
        write_json(folder / "metadata.json", metadata)
        folder.rename(result)
    return result
