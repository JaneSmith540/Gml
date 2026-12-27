"""对象按计算结果登记，在同一个工作台内跨内核保留。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import polars as pl

from package.runtime.engine import WorkflowSession
from package.runtime.objects import ObjectStore
from package.shared._error import GmlError


def _group(*members, **extra):
    return {"name": "预处理", "members": list(members), "x": 0, "y": 0, **extra}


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
    def test_training_versions_fold_identity_and_restore(self):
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
        other = ObjectStore(self.root)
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
