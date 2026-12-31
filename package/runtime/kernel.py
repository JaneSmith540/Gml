"""在常驻 Python 进程中保存工作流对象，调用端只接收预览。"""

from contextlib import nullcontext
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from package.nodes.custom import current_pieces, use_pieces
from package.nodes.custom.execute import Outputs
from package.shared._error import kernel as checks
from package.shared._error.parameters import check_integer
from package.shared._error.prediction import fitted_model
from package.shared._error.preview import check_columns
from package.shared.table_preview import column_stats
from package.shared.profile import overview
from package.shared.training import TrainingResult

from .comparison import compare_reports, model_evaluations
from .download import write_download
from .engine import WorkflowSession
from .project import ObjectDirectory
from .preview import preview_result, result_table
from .save import artifact_kind, save_result

PAGE_SIZE = 25


def _validation_table(values, target):
    """训练拼图和它的模型出口共用本次验证表。对象栏模型不携带样本。"""
    result = values.get(target.partition(".")[0])
    if not isinstance(result, TrainingResult) or result.task not in (
        "classification",
        "regression",
    ):
        return None
    prepared = result.prepared
    data = prepared.other
    if data is not None and data.height and prepared.target in data.columns:
        return data


class _Workspace:
    def __init__(self, directory, output_directory, objects=None):
        self.objects = objects
        self.session = WorkflowSession(
            directory=directory,
            output_directory=output_directory,
            object_reader=objects.read if objects else None,
        )
        self.latest = None
        self.inspected = None

    def handle(self, action, request, transfer=None):
        if action == "column-hints":
            return self.session.cached_columns(request["graph"], request["target"])
        if action == "columns":
            # 配置参数时可查询上游列名，同时保留结果面板正在翻阅的那次运行。
            return self.session.columns(
                request.get("graph"), target=request.get("target")
            )
        if action == "object-preview":
            # 独立保存当前查看的版本，翻页和下载都不能覆盖画布的运行结果。
            target = request.get("id")
            value = self.objects.read(request.get("kind"), target)
            self.inspected = {
                "runId": uuid4().hex,
                "target": target,
                "values": {target: value},
                "executed": [],
                "reused": [],
                "custom": set(),
                "evaluations": {},
                "objectId": target,
            }
            current = self.inspected
            offset = 0
        elif action in ("run", "run-all"):
            graph = request.get("graph")
            if action == "run":
                target = request.get("target")
                value = self.session.run(graph, target=target)
                # 上游已计算的拼图也可以回看，不读取尚未生成的延迟出口。
                values = {**self.session.last_values, target: value}
            else:
                values = self.session.run_all(graph)
                target = next(reversed(values))
            # 自定义拼图的命名输出已全部计算，可以单独查看。
            for key, result in list(values.items()):
                if isinstance(result, Outputs):
                    values.update(
                        {f"{key}.{name}": item for name, item in vars(result).items()}
                    )
            # 只列出实际用过的延迟出口，查看结果不会顺便训练或生成预测。
            for ref in self.session.executed + self.session.reused:
                key, dot, name = ref.partition(".")
                if dot:
                    values[ref] = vars(values[key])[name]
            self.latest = {
                "custom": {
                    key
                    for key, node in graph["nodes"].items()
                    if node["type"].startswith("custom.")
                },
                "runId": uuid4().hex,
                "target": target,
                "values": values,
                "evaluations": model_evaluations(graph, values),
                "comparison": compare_reports(graph, values)
                if action == "run-all"
                else None,
                "executed": list(self.session.executed),
                "reused": list(self.session.reused),
            }
            self.inspected = None
            current = self.latest
            offset = 0
        else:
            # 翻页和保存共用运行编号，不能再次执行训练或导出。
            current = self.latest
            if self.inspected and request.get("runId") == self.inspected["runId"]:
                current = self.inspected
            checks.require_page(current, request.get("runId"))
            target = request.get(
                "target", current["target"] if action == "page" else None
            )
            checks.require_result(current["values"], target)
            value = current["values"][target]
            if action == "importance":
                from package.shared.importance import permutation

                model = fitted_model(value, port="model")
                data_id = request.get("dataId")
                data = (
                    self.objects.read("data", data_id)
                    if data_id not in (None, "")
                    else _validation_table(current["values"], target)
                )
                return permutation(
                    model,
                    data,
                    metric=request.get("metric"),
                    repeats=request.get("repeats"),
                    seed=request.get("seed"),
                )
            if action in ("download", "column-stats", "profile-object"):
                frame = result_table(
                    value, table=request.get("table"), fold=request.get("fold")
                )
                if action == "column-stats":
                    names = request.get("columns")
                    check_columns(frame, names, PAGE_SIZE)
                    return {
                        "columns": column_stats(
                            frame,
                            names,
                            request.get("metrics"),
                            request.get("distribution", True),
                        )
                    }
                if (
                    action == "profile-object"
                    or "columns" in request
                    or "metrics" in request
                ):
                    names = request.get("columns")
                    check_columns(frame, names, frame.width)
                    frame = overview(frame, names, request.get("metrics"))
                    if action == "profile-object":
                        key = self.objects.record_profile(
                            target, request["table"], frame
                        )
                        return {"id": key, "objects": self.objects.list()}
                return write_download(frame, transfer)
            if action == "save":
                return save_result(
                    value,
                    request,
                    directory=self.session.output_directory,
                    transfer=transfer,
                )
            offset = request.get("offset")
            check_integer("offset", offset, "起始行", 0, 2**31 - 1)

        info = current.copy()
        evaluations = info.pop("evaluations")
        values = info.pop("values")
        custom = target.partition(".")[0] in info.pop("custom")
        response = {
            **info,
            "target": target,
            "targets": list(values),
            "artifactKind": artifact_kind(values[target]),
            "offset": offset,
            "limit": PAGE_SIZE,
            "preview": preview_result(
                values[target],
                offset=offset,
                limit=PAGE_SIZE,
                fold=request.get("fold"),
                custom=custom,
            ),
        }
        if "model" in response["preview"]:
            reports = evaluations.get(target.partition(".")[0], [])
            if not reports and self.objects:
                reports = self.objects.evaluations(values[target])
            model = response["preview"]["model"]
            model["evaluations"] = reports
            model["hasValidation"] = _validation_table(values, target) is not None
        if action in ("run", "run-all") and self.objects is not None:
            # 只登记运行和预览均已成功的对象。翻页、查询列名不产生新版本。
            self.objects.record(graph, self.session.last_values, evaluations)
            response["objects"] = self.objects.list()
        return response


def _serve(connection, directory, output_directory, pieces, stores):
    workspaces = {}
    with connection, checks.serving(), use_pieces(pieces):
        while True:
            action, request, transfer = json.loads(connection.recv_bytes())
            key = request.get("workspace", "empty")
            if key not in workspaces:
                workspaces[key] = _Workspace(
                    directory, output_directory, stores.open(key)
                )
            reply = checks.reply(workspaces[key].handle, action, request, transfer)
            connection.send_bytes(json.dumps(reply, allow_nan=False).encode())


class LocalKernel:
    """按需启动一个独立的 Python 进程。每个起点各自保留会话和最近一次结果。"""

    def __init__(
        self,
        *,
        directory=None,
        output_directory=None,
        timeout=300,
        pieces=None,
        project_objects=None,
    ):
        self.directory = directory
        self.output_directory = output_directory
        self.timeout = timeout
        self.pieces = current_pieces() if pieces is None else pieces
        # 只有临时对象目录随本机服务关闭而清理。
        self._project_objects = project_objects
        self._objects = None
        self._commands = Lock()
        self._lock = Lock()
        self._process = self._connection = None

    def _stores(self):
        if self._project_objects is not None:
            return self._project_objects
        if self._objects is None:
            self._objects = TemporaryDirectory(prefix="gml-objects-")
        return ObjectDirectory(Path(self._objects.name))

    def _start(self):
        context = get_context("spawn")
        self._connection, child = context.Pipe()
        with child:
            self._process = context.Process(
                target=_serve,
                args=(
                    child,
                    self.directory,
                    self.output_directory,
                    self.pieces,
                    self._stores(),
                ),
                daemon=True,
            )
            self._process.start()

    def _stop(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._process is not None:
            if self._process.pid is not None:
                self._process.join(timeout=1)
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join()
            self._process.close()
            self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._stop()
            if self._objects is not None:
                self._objects.cleanup()
                self._objects = None

    def request(self, action, payload, *, transfer=None):
        checks.check_request(action, payload)
        # 先拒绝并发操作指令，避免重复训练或导出。后台读取只占用连接。
        # 列名提示可以跳过，用户操作和对象栏刷新则短暂等待连接释放。
        background = action in ("column-hints", "objects")
        command = nullcontext() if background else checks.exclusive(self._commands)
        timeout = 0 if action == "column-hints" else 0.25
        with command, checks.exclusive(self._lock, timeout=timeout):
            if action == "column-hints" and (
                self._process is None or not self._process.is_alive()
            ):
                return None
            if action in ("objects", "rename-object"):
                # 只读写目录信息，不为打开对象栏启动计算进程。
                if (
                    self._objects is None
                    and self._project_objects is None
                    and action == "objects"
                ):
                    return {"objects": []}
                store = self._stores().open(payload.get("workspace", "empty"))
                if action == "rename-object":
                    store.rename(payload.get("id"), payload.get("name"))
                return {"objects": store.list()}
            if action == "reset":
                self._stop()
                return {}
            with checks.exchange(self._stop):
                if self._process is None or not self._process.is_alive():
                    self._stop()
                    self._start()
                self._connection.send_bytes(
                    json.dumps([action, payload, transfer], allow_nan=False).encode()
                )
                checks.check_response(self._connection, self.timeout)
                message = json.loads(self._connection.recv_bytes())
            return checks.unpack(message)
