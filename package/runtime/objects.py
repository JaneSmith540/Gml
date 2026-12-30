"""按工作区保存公开的表和独立模型，重启内核后仍可读取原版本。"""

from contextlib import closing, contextmanager
from hashlib import sha256
import hmac
import json
from pathlib import Path
import pickle
import re
import sqlite3
import sys
from uuid import uuid4
from weakref import WeakKeyDictionary, WeakValueDictionary

import polars as pl

from package.nodes.catalog import active_params, bind
from package.nodes.split.execute import Split
from package.shared._error import artifacts, mirror, objects
from package.shared._error.node import importing_sklearn
from package.shared._error.storage import check_files
from package.shared._error.workflow import check_groups, check_name
from package.shared.folds import FoldSource
from package.shared.ml.registry import training_models
from package.shared.protocol.workflow import group_output_public, ref_id
from package.shared.training import Fitted, TrainingResult


def _outputs(kind, value):
    if kind.startswith(("custom.", "object.")):
        return
    if isinstance(value, pl.DataFrame):
        yield "output", value
    elif isinstance(value, Split):
        yield "first", value.first
        yield "second", value.second
    elif isinstance(value, TrainingResult):
        yield "fitted", value.fitted
        # 读取预测表会触发逐折训练。只登记已在本次或之前的运行中生成的表。
        if "predictions" in vars(value):
            yield "predictions", value.predictions


def _table_name(node, port, groups, layers, ref):
    for key in layers:
        label = groups[key].get("interface", {}).get("outputs", {}).get(ref)
        if label:
            return label
    spec, _ = bind(node["type"])
    params = node.get("params", {})
    if port != "output":
        return spec["outputLabels"][port]
    if "name" in node:
        return node["name"]
    if node["type"] == "dataset.Sklearn@1":
        key = params.get("dataset", "load_iris")
        return spec["params"]["dataset"]["functions"][key]["label"]
    if node["type"] == "dataset.File@1":
        return re.sub(r"^[0-9a-f]{12}-", "", params.get("file", "")) or spec["label"]
    return spec.get("outputLabel", spec["label"])


def _model(graph, key, ref, layers, value):
    # 每条路径只认最外层声明这个出口的组合。普通的内部训练不单独登记。
    groups = graph.get("groups", {})
    info = {"output": ref, "algorithm": value.model_id, "custom": bool(layers)}
    if value.provider == "gml":
        info["provider"] = value.provider
    if not layers:
        info["source"] = key
        name = training_models(include_tabular=value.provider != "gml")[
            value.model_id
        ].label
        yield ("builtin", key, value.model_id), name, info, value
        return
    for source in layers:
        group = groups[source]
        if group.get("modelOutput") != ref:
            continue
        info["source"] = source
        if call := group.get("call"):
            info["definitionVersion"] = call["version"]
            name = graph["definitions"][call["definition"]]["name"]
            yield ("definition", call["definition"]), name, info, value
        else:
            yield ("group", source), group["name"], info, value
        return


def _published(graph, values):
    nodes = graph["nodes"]
    groups = graph.get("groups", {})
    parents = {child: key for key, g in groups.items() for child in g["members"]}
    descendants = check_groups(groups, nodes) if groups else {}
    for key, node in nodes.items():
        if key not in values:
            continue
        layers = []
        parent = parents.get(key)
        while parent:
            layers.append(parent)
            parent = parents.get(parent)
        layers.reverse()
        for port, value in _outputs(node["type"], values[key]):
            ref = f"{key}.{port}"
            if layers and not group_output_public(
                layers[0], ref, groups, nodes, descendants
            ):
                continue
            if isinstance(value, Fitted):
                yield from _model(graph, key, ref, layers, value)
                continue
            name = _table_name(node, port, groups, layers, ref)
            info = {
                "source": layers[0] if layers else key,
                "output": key if port == "output" else ref,
                "rows": value.height,
                "columns": value.width,
            }
            # 更换数据源时单独编号，避免把葡萄酒表登记成鸢尾花的另一个版本。
            params = node.get("params", {})
            dataset = (
                params.get("dataset", "load_iris")
                if node["type"] == "dataset.Sklearn@1"
                else params.get("file")
            )
            yield ("data", ref, node["type"], dataset), name, info, value


def _frame(table):
    # Polars 只保存列，另外保留工作台在表外记录的属性。
    fields = (
        "row_ids",
        "task",
        "target",
        "fold_side",
        "quantiles",
        "labels",
        "time_column",
        "series_column",
    )
    return table, {k: getattr(table, k) for k in fields if hasattr(table, k)}


def _restore(state):
    table, attrs = state
    for key, value in attrs.items():
        setattr(table, key, value)
    return table


def _header(kind, info):
    # 格式、Python 主次版本和依赖版本共同决定能否还原对象。
    versions = ["gml-object-v1", sys.version_info[:2], pl.__version__]
    if kind == "model" and info.get("provider") != "gml":
        with importing_sklearn():
            import sklearn

        versions.append(sklearn.__version__)
    return json.dumps(versions).encode() + b"\n"


def _signature(key, fields, *chunks):
    # 绑定版本和来源，防止调换两条记录。用户可修改的名称和别名不参与签名。
    mac = hmac.new(key, json.dumps(fields).encode() + b"\n", sha256)
    for chunk in chunks:
        mac.update(chunk)
    return mac.digest()


def _verified_payload(key, fields, kind, payload):
    # 先验证同一份字节，再检查环境和反序列化，避免重新读盘。
    size = sha256().digest_size
    if not isinstance(payload, bytes) or len(payload) <= size:
        objects.invalid_signature()
    content = memoryview(payload)[size:]
    if not hmac.compare_digest(payload[:size], _signature(key, fields, content)):
        objects.invalid_signature()
    header = _header(kind, json.loads(fields[-1]))
    if not payload.startswith(header, size):
        objects.incompatible_version()
    return content[len(header) :]


class ObjectStore:
    """持久目录使用项目密钥。只有本次服务独占的临时目录可以省略密钥。"""

    def __init__(self, directory: Path, *, signing_key: bytes | None = None):
        objects.check_key(signing_key)
        self._signing_key = signing_key
        self._path = Path(directory) / "objects.sqlite"
        self._known = WeakValueDictionary()
        self._cache = WeakValueDictionary()
        self._evaluations = WeakKeyDictionary()
        self._fold_ids = WeakKeyDictionary()
        self._folds = WeakValueDictionary()
        with objects.storage():
            self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS families (
                    id TEXT PRIMARY KEY, origin TEXT UNIQUE, name TEXT
                );
                CREATE TABLE IF NOT EXISTS objects (
                    id TEXT PRIMARY KEY, family TEXT, kind TEXT, version INTEGER,
                    alias TEXT, info TEXT, payload BLOB, UNIQUE (family, version)
                );
            """)

    @contextmanager
    def _open(self):
        with objects.storage():
            check_files(self._path, "OBJECT_STORE_FAILED", "对象")
            with closing(sqlite3.connect(self._path)) as db, db:
                db.execute("PRAGMA trusted_schema = OFF")
                yield db

    def _dump(self, value, params):
        if isinstance(value, Fitted):
            # 仅保存独立预测器和训练参数。逐折训练上下文与训练表留在会话里。
            return pickle.dumps((value, params), protocol=5)
        fold = None
        if source := getattr(value, "fold_source", None):
            # 两张切片分别保存，读取时要能识别来自同一次划分的两个出口。
            key = self._fold_ids.setdefault(source, uuid4().hex)
            self._folds[key] = source
            fold = key, _frame(source.data), source.plan, source.current
        return pickle.dumps((_frame(value), fold), protocol=5)

    def _load(self, kind, payload):
        if kind == "model":
            value, params = pickle.loads(payload)
            artifacts.require_loaded(isinstance(value, Fitted), "模型")
            self._evaluations[value] = params.get("_evaluations", [])
            return value
        state, fold = pickle.loads(payload)
        result = _restore(state)
        if fold:
            key, frame, plan, current = fold
            source = self._folds.get(key)
            if source is None:
                source = FoldSource(_restore(frame), plan, current)
                self._folds[key] = source
                self._fold_ids[source] = key
            result.fold_source = source
        return result

    def evaluations(self, value):
        return self._evaluations.get(value, []) if isinstance(value, Fitted) else []

    def _insert(self, db, series, name, info, value, params):
        origin = json.dumps(series)
        db.execute(
            "INSERT OR IGNORE INTO families VALUES (?, ?, ?)",
            (uuid4().hex, origin, name),
        )
        family, version = db.execute(
            """SELECT f.id, COALESCE(MAX(o.version), 0) + 1
               FROM families f LEFT JOIN objects o ON o.family = f.id
               WHERE f.origin = ?""",
            (origin,),
        ).fetchone()
        kind = "model" if isinstance(value, Fitted) else "data"
        fields = (uuid4().hex, family, kind, version, json.dumps(info))
        payload = self._dump(value, params)
        if self._signing_key is not None:
            header = _header(kind, info)
            tag = _signature(self._signing_key, fields, header, payload)
            payload = b"".join((tag, header, payload))
        db.execute(
            "INSERT INTO objects VALUES (?, ?, ?, ?, NULL, ?, ?)",
            (*fields, payload),
        )
        return fields[0]

    def record_profile(self, target, table, frame):
        """只在用户明确保存概览时登记整张统计表，沿用数据对象的版本和存储规则。"""
        info = {
            "source": ref_id(target),
            "output": target,
            "rows": frame.height,
            "columns": frame.width,
        }
        with self._open() as db, artifacts.saving():
            return self._insert(
                db, ("profile", target, table), "列概览", info, frame, {}
            )

    def record(self, graph, values, evaluations=None):
        """只在成功运行后登记新对象。列名查询算出的缓存可在首次正式运行时登记。"""
        pending = {}
        with self._open() as db, artifacts.saving():
            for series, name, info, value in _published(graph, values):
                key = (series, info["output"])
                if self._known.get(key) is value:
                    continue
                kind = "model" if isinstance(value, Fitted) else "data"
                source = ref_id(info["output"])
                params = active_params(graph["nodes"][source])
                if kind == "model" and (definition := values[source].definition):
                    # 记录本次训练使用的配置，断开连线后才生效的设置留在工作流中。
                    params = {**params, **definition.to_params()}
                if kind == "model" and evaluations and source in evaluations:
                    # 仅保留该版本生成时已有的整体指标，不保存预测表和训练上下文。
                    params = {**params, "_evaluations": evaluations[source]}
                self._insert(db, series, name, info, value, params)
                pending[key] = value
        # 事务失败时不发布任何 ID。弱引用避免对象栏长期占用执行缓存中的内存。
        self._known.update(pending)

    def read(self, kind, object_id):
        mirror.check_id(object_id)
        if kind not in ("data", "model"):
            mirror.unavailable(object_id)
        cached = self._cache.get((kind, object_id))
        if cached is not None:
            return cached
        with self._open() as db:
            row = db.execute(
                """SELECT id, family, kind, version, info, payload FROM objects
                   WHERE id = ? AND kind = ?""",
                (object_id, kind),
            ).fetchone()
        if row is None:
            mirror.unavailable(object_id)
        with artifacts.loading("对象"):
            *fields, payload = row
            if self._signing_key is not None:
                payload = _verified_payload(self._signing_key, fields, kind, payload)
            result = self._load(kind, payload)
        self._cache[kind, object_id] = result
        return result

    def rename(self, object_id, name):
        mirror.check_id(object_id)
        check_name(name, "对象名称")
        args = (name.strip(), object_id)
        with self._open() as db:
            if db.execute("UPDATE families SET name = ? WHERE id = ?", args).rowcount:
                return
            if not db.execute(
                "UPDATE objects SET alias = ? WHERE id = ?", args
            ).rowcount:
                mirror.unavailable(object_id)

    def list(self):
        with self._open() as db:
            rows = db.execute(
                """SELECT o.id, o.kind, o.family, f.name, o.version, o.alias, o.info
                   FROM objects o JOIN families f ON o.family = f.id ORDER BY o.rowid"""
            )
            return [
                {
                    **objects.catalog_info(info),
                    "id": key,
                    "kind": kind,
                    "family": family,
                    "name": name,
                    "version": version,
                    **({"alias": alias} if alias else {}),
                }
                for key, kind, family, name, version, alias, info in rows
            ]
