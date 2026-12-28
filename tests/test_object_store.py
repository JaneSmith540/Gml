"""对象按计算结果登记，在同一个工作台内跨内核保留。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import polars as pl

from package.runtime.engine import WorkflowSession
from package.runtime.objects import ObjectStore
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError
from package.shared.protocol.workflow import decode

_KEY = b"x" * 32


def _group(*members, **extra):
    return {"name": "预处理", "members": list(members), "x": 0, "y": 0, **extra}


def _check_rejected(test, store, item, code):
    with patch("package.runtime.objects.pickle.loads") as loads:
        with test.assertRaises(GmlError) as error:
            store.read(item["kind"], item["id"])
        loads.assert_not_called()
    test.assertEqual(error.exception.code, code)


class ObjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "store"
        self.store = ObjectStore(self.root)

    def test_only_public_tables_can_be_registered_and_mirrors_are_excluded(self):
        frame = pl.DataFrame({"编号": ["001", "002"]})
        graph = {
            "nodes": {
                "raw": {"type": "dataset.File@1"},
                "head": {"type": "table.FirstRows@1", "inputs": {"data": "raw"}},
                "hidden": {"type": "dataset.File@1"},
                "custom": {"type": "custom.Example@1"},
                "mirror": {"type": "object.Data@1"},
            },
            "groups": {
                "g": _group(
                    "raw",
                    "head",
                    "hidden",
                    interface={
                        "outputs": {"hidden.output": None, "head.output": "样本"}
                    },
                )
            },
        }
        values = dict.fromkeys(graph["nodes"], frame)
        self.store.record(graph, values)
        self.store.record(graph, values)
        [item] = self.store.list()
        self.assertEqual(
            (item["source"], item["output"], item["name"]), ("g", "head", "样本")
        )
        self.assertEqual((item["rows"], item["columns"]), (2, 1))
        self.assertTrue(ObjectStore(self.root).read("data", item["id"]).equals(frame))
        for key in ("../data", "", None, 123, "f" * 32):
            with self.assertRaises(GmlError):
                self.store.read("data", key)
            with self.assertRaises(GmlError):
                self.store.rename(key, "样本")
        with self.assertRaises(GmlError):
            self.store.read("model", item["id"])
        with self.assertRaises(GmlError):
            ObjectStore(self.root.parent / "other").read("data", item["id"])
        for name in (False, [], None, " ", "多\n行", "名" * 41):
            with self.assertRaises(GmlError):
                self.store.rename(item["id"], name)

    def test_distinct_files_keep_distinct_series_and_immutable_tables(self):
        node = {"type": "dataset.File@1", "params": {"file": "一.csv"}}
        graph = {"nodes": {"raw": node}}
        frame = pl.DataFrame({"销量": [1]})
        self.store.record(graph, {"raw": frame})
        frame[0, 0] = 2
        node["params"]["file"] = "二.csv"
        self.store.record(graph, {"raw": frame.clone()})
        first, second = self.store.list()
        self.assertEqual((first["name"], second["name"]), ("一.csv", "二.csv"))
        self.assertNotEqual(first["family"], second["family"])
        self.assertEqual(self.store.read("data", first["id"]).item(), 1)
        self.assertEqual(self.store.read("data", second["id"]).item(), 2)

    def test_failed_write_rolls_back_all_objects_and_does_not_allocate_versions(self):
        graph = {"nodes": {k: {"type": "dataset.File@1"} for k in ("x", "y")}}
        values = {k: pl.DataFrame({"列": [k]}) for k in graph["nodes"]}
        with patch.object(self.store, "_dump", side_effect=[b"first", OSError()]):
            with self.assertRaises(GmlError):
                self.store.record(graph, values)
        self.assertEqual(self.store.list(), [])
        self.store.record(graph, values)
        self.assertEqual([i["version"] for i in self.store.list()], [1, 1])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_only_the_fitted_model_is_saved_with_its_active_options(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.Sklearn@1"},
                "forest": {
                    "type": "model.Define@1",
                    "params": {
                        "algorithm": "forest",
                        "max_depth": 3,
                        "seed": 17,
                        "kwargs": {"n_estimators": 4},
                    },
                },
                "fit": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "raw", "definition": "forest"},
                    "params": {"target": "target", "algorithm": "tree", "max_depth": 2},
                },
            },
        }
        values = WorkflowSession().run_all(graph)
        with patch.object(self.store, "_dump", wraps=self.store._dump) as dump:
            self.store.record(graph, values)
        [model] = [item for item in self.store.list() if item["kind"] == "model"]
        self.assertEqual(model["algorithm"], "RandomForestClassifier")
        [params] = [
            args[1]
            for args, _ in dump.call_args_list
            if args[0] is values["fit"].fitted
        ]
        self.assertEqual(
            params, {"target": "target", **graph["nodes"]["forest"]["params"]}
        )
        restored = ObjectStore(self.root).read("model", model["id"])
        self.assertEqual(restored.model.max_depth, 3)
        self.assertEqual(restored.model.random_state, 17)
        self.assertEqual(len(restored.model.estimators_), 4)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_training_versions_fold_identity_and_restore(self):
        self.store = ObjectStore(self.root, signing_key=_KEY)
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {"type": "dataset.Sklearn@1"},
                "split": {
                    "type": "table.Split@1",
                    "inputs": {"data": "raw"},
                    "params": {"target": "target", "method": "kfold", "folds": 3},
                },
                "prep": {
                    "type": "table.Prepare@1",
                    "inputs": {"data": "split.first", "other": "split.second"},
                },
                "fit": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "prep.prepared"},
                    "params": {"algorithm": "tree", "max_depth": 2},
                },
            },
        }
        session = WorkflowSession()
        session.columns(graph, target="split.first")
        first = session.run_all(graph)
        self.store.record(graph, session.last_values)
        self.assertNotIn("predictions", vars(first["fit"]))
        items = {entry["output"]: entry for entry in self.store.list()}
        self.assertEqual(
            list(items), ["raw", "split.first", "split.second", "fit.fitted"]
        )
        model = items["fit.fitted"]
        self.assertEqual(model["algorithm"], "DecisionTreeClassifier")
        self.assertFalse(model["custom"])
        other = ObjectStore(self.root, signing_key=_KEY)
        other.rename(model["family"], "分类器")
        other.rename(model["id"], "基准")
        for params in ({}, {"max_depth": 4}, {"algorithm": "linear"}):
            graph["nodes"]["fit"]["params"].update(params)
            session.run_all(graph)
            self.store.record(graph, session.last_values)
        base, newer, linear = [x for x in self.store.list() if x["kind"] == "model"]
        self.assertEqual((base["name"], base["alias"]), ("分类器", "基准"))
        self.assertEqual((newer["name"], newer["version"]), ("分类器", 2))
        self.assertNotIn("alias", newer)
        self.assertNotEqual(base["family"], linear["family"])
        self.assertEqual(linear["version"], 1)
        with patch("sklearn.__version__", "0.0"):
            _check_rejected(self, other, base, "OBJECT_VERSION_MISMATCH")
        old = other.read("model", base["id"])
        self.assertIs(old, other.read("model", base["id"]))
        self.assertEqual(old.model.max_depth, 2)
        train, test = [
            other.read("data", items["split." + side]["id"])
            for side in ("first", "second")
        ]
        self.assertIsNotNone(train.fold_source)
        self.assertIs(train.fold_source, test.fold_source)
        self.assertEqual(train.target, "target")
        self.assertTrue(train.row_ids.equals(first["split"].first.row_ids))
        self.assertEqual(
            old.predict(test).tolist(), first["fit"].fitted.predict(test).tolist()
        )
        preds = session.run(graph, target="fit.predictions")
        self.store.record(graph, session.last_values)
        self.assertEqual(preds.height, 150)
        self.assertEqual(len(self.store.list()), 7)
        self.assertEqual(self.store.list()[-1]["output"], "fit.predictions")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_classifier_example_keeps_both_depths_separate_from_builtin(self):
        path = Path(__file__).resolve().parents[1] / "examples/iris-classifier.gml.json"
        graph = decode(path.read_bytes())
        self.assertEqual(parse_python(generate_python(graph), base=graph), graph)
        nodes = graph["nodes"]
        nodes["builtin"] = {
            "type": "table.Fit@1",
            "inputs": {"data": "split.first"},
            "params": nodes["define"]["params"].copy(),
        }
        session = WorkflowSession()
        first = session.run_all(graph)
        self.store.record(graph, session.last_values)
        table = first["split"].second
        expected = first["fit"].fitted.predict(table).tolist()
        self.assertEqual(first["builtin"].fitted.predict(table).tolist(), expected)

        nodes["define"]["params"]["max_depth"] = 8
        session.run_all(graph)
        self.assertCountEqual(session.executed, ["define", "fit"])
        self.store.record(graph, session.last_values)

        reopened = ObjectStore(self.root)
        models = [item for item in reopened.list() if item["kind"] == "model"]
        [builtin] = [item for item in models if not item["custom"]]
        v1, v2 = [item for item in models if item["custom"]]
        self.assertNotEqual(builtin["family"], v1["family"])
        self.assertEqual(v1["family"], v2["family"])
        self.assertEqual((builtin["version"], v1["version"], v2["version"]), (1, 1, 2))
        self.assertEqual(
            {item["algorithm"] for item in models}, {"RandomForestClassifier"}
        )
        old, new = [reopened.read("model", item["id"]) for item in (v1, v2)]
        self.assertEqual((old.model.max_depth, new.model.max_depth), (6, 8))
        self.assertEqual(old.predict(table).tolist(), expected)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_public_model_output_and_shared_definition(self):
        fit = {
            "type": "table.Fit@1",
            "inputs": {"data": "raw"},
            "params": {"target": "target", "algorithm": "tree"},
        }
        graph = {
            "schemaVersion": 1,
            "nodes": {"raw": {"type": "dataset.Sklearn@1"}, "a": fit, "b": fit},
            "groups": {"one": _group("a"), "two": _group("b")},
        }
        session = WorkflowSession()
        session.run_all(graph)
        self.store.record(graph, session.last_values)
        self.assertEqual([v["output"] for v in self.store.list()], ["raw"])
        snapshot = {
            "schemaVersion": 1,
            "nodes": {"fit": {"type": "table.Fit@1"}},
            "groups": {"root": _group("fit", modelOutput="fit.fitted")},
        }
        graph["definitions"] = {"d": {"name": "分类器", "versions": [snapshot]}}
        for node, key in (("a", "one"), ("b", "two")):
            graph["groups"][key].update(
                call={
                    "definition": "d",
                    "version": 1,
                    "bindings": {"root": key, "fit": node},
                },
                modelOutput=f"{node}.fitted",
            )
        session.run_all(graph)
        self.assertEqual(session.executed, [])
        self.store.record(graph, session.last_values)
        self.store.record(graph, session.last_values)
        _, a, b = self.store.list()
        self.assertTrue(a["custom"])
        self.assertEqual(a["family"], b["family"])
        self.assertEqual((a["version"], b["version"]), (1, 2))
        self.assertEqual((b["name"], b["definitionVersion"]), ("分类器", 1))
        self.assertEqual((a["source"], b["source"]), ("one", "two"))


class SignedObjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.graph = {"nodes": {"raw": {"type": "dataset.File@1"}}}
        self.store = ObjectStore(self.root, signing_key=_KEY)
        self.store.record(self.graph, {"raw": pl.DataFrame({"列": [1]})})
        [self.item] = self.store.list()

    def test_unsigned_and_wrong_key_never_reach_pickle(self):
        with self.assertRaises(GmlError):
            ObjectStore(self.root, signing_key=b"")
        other = ObjectStore(self.root, signing_key=b"y" * 32)
        _check_rejected(self, other, self.item, "OBJECT_INTEGRITY_FAILED")
        temporary = ObjectStore(self.root)
        temporary.record(self.graph, {"raw": pl.DataFrame({"列": [2]})})
        first, unsigned = self.store.list()
        _check_rejected(self, self.store, unsigned, "OBJECT_INTEGRITY_FAILED")
        self.assertEqual(self.store.read("data", first["id"]).item(), 1)

    def test_modified_payload_or_identity_never_reaches_pickle(self):
        with self.store._open() as db:
            (original,) = db.execute("SELECT payload FROM objects").fetchone()
        key = self.item["id"]
        for label, fields in (
            ("截断", (key, "data", 1, original[:-1])),
            ("追加", (key, "data", 1, original + b"!")),
            ("丢失", (key, "data", 1, None)),
            ("替换 ID", ("f" * 32, "data", 1, original)),
            ("替换类型", (key, "model", 1, original)),
            ("替换版本", (key, "data", 5, original)),
        ):
            with self.subTest(label=label):
                with self.store._open() as db:
                    db.execute(
                        "UPDATE objects SET id = ?, kind = ?, version = ?, payload = ?",
                        fields,
                    )
                [item] = self.store.list()
                _check_rejected(self, self.store, item, "OBJECT_INTEGRITY_FAILED")

    def test_environment_change_only_blocks_reading_old_versions(self):
        with patch("package.runtime.objects.sys.version_info", (3, 99)):
            _check_rejected(self, self.store, self.item, "OBJECT_VERSION_MISMATCH")
        with patch("polars.__version__", "0.0"):
            reopened = ObjectStore(self.root, signing_key=_KEY)
            _check_rejected(self, reopened, self.item, "OBJECT_VERSION_MISMATCH")
            reopened.record(self.graph, {"raw": pl.DataFrame({"列": [2]})})
            first, second = reopened.list()
            self.assertEqual(first, self.item)
            self.assertEqual(second["version"], 2)
            self.assertEqual(reopened.read("data", second["id"]).item(), 2)

    def test_broken_info_does_not_hide_other_versions(self):
        with self.store._open() as db:
            db.execute("UPDATE objects SET info = '{'")
        self.store.record(self.graph, {"raw": pl.DataFrame({"列": [2]})})
        broken, newer = self.store.list()
        self.assertEqual(broken["output"], "对象说明已损坏")
        _check_rejected(self, self.store, broken, "OBJECT_INTEGRITY_FAILED")
        self.assertEqual(self.store.read("data", newer["id"]).item(), 2)

    def test_recheck_database_and_side_files_before_each_open(self):
        database = self.root / "objects.sqlite"
        with self.store._open() as db:
            self.assertEqual(db.execute("PRAGMA trusted_schema").fetchone(), (0,))
        for suffix in ("-journal", "-wal", "-shm", ".copy"):
            with self.subTest(suffix=suffix):
                origin = self.root / "other"
                if suffix == ".copy":
                    origin = database
                else:
                    origin.write_bytes(b"test")
                link = self.root / ("objects.sqlite" + suffix)
                link.hardlink_to(origin)
                with self.assertRaises(GmlError) as error:
                    self.store.list()
                self.assertEqual(error.exception.code, "OBJECT_STORE_FAILED")
                link.unlink()
        self.assertEqual(self.store.list(), [self.item])
