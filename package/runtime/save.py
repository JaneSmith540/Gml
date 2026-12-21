"""从保留的运行结果中保存工件。保存操作不执行工作流。"""

from zipfile import ZipFile

from package.nodes.evaluate.execute import Report
from package.shared._error import artifacts as checks

from .artifacts import save_data, save_report
from .artifacts.model.result import model_kind, save_model_result
from .preview import result_table


def artifact_kind(value):
    """表格按预览中的表名保存，模型与评估使用各自的完整结果。"""
    return "report" if isinstance(value, Report) else model_kind(value)


def _write(value, request, directory):
    if request.get("kind") == "data":
        frame = result_table(
            value, table=request.get("table"), fold=request.get("fold")
        )
        return save_data(frame, directory=directory)
    kind = artifact_kind(value)
    if (
        not kind
        or request.get("kind") != kind
        or "table" in request
        or "fold" in request
    ):
        checks.invalid_selection()
    if kind == "report":
        return save_report(value, directory=directory)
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
