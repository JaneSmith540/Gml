"""从保留的运行结果中保存工件。保存操作不执行工作流。"""

from zipfile import ZipFile

from package.shared._error import artifacts as checks

from .artifacts import save_data
from .artifacts.model.result import model_kind, save_model_result
from .preview import result_table


def _write(value, request, directory):
    if request.get("kind") == "data":
        frame = result_table(
            value, table=request.get("table"), fold=request.get("fold")
        )
        return save_data(frame, directory=directory)
    kind = model_kind(value)
    if (
        not kind
        or request.get("kind") != kind
        or "table" in request
        or "fold" in request
    ):
        checks.invalid_selection()
    return save_model_result(value, directory=directory)


def save_result(value, request, *, directory, transfer=None):
    """指定目录时保留完整工件目录。临时保存时只向浏览器发送压缩包。"""
    folder = _write(value, request, transfer or directory)
    with checks.saving():
        files = sorted(path.name for path in folder.iterdir())
        if transfer is None:
            return {"folder": str(folder), "files": files}
        archive = folder.with_suffix(".zip")
        with ZipFile(archive, "x") as bundle:
            for name in files:
                bundle.write(folder / name, name)
        return {"file": archive.name}
