"""组合定义需要独立校验，只有实际调用中的拼图参与运行。"""

from copy import deepcopy
import unittest

from package.shared._error import GmlError
from package.shared.protocol.workflow import validate_graph


def _group(*members):
    return {"name": "抽样", "members": list(members), "x": 1, "y": 2}


def _call(key, instance, **bindings):
    return {"definition": key, "version": 1, "bindings": {"root": instance, **bindings}}


class DefinitionTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = {
            "schemaVersion": 1,
            "nodes": {"head": {"type": "table.FirstRows@1"}},
            "groups": {"root": _group("inner"), "inner": _group("head")},
        }
        self.definition = {"name": "抽样", "versions": [self.snapshot]}
        self.call = _call("sample", "copy", inner="sub", head="part")
        self.graph = {
            "schemaVersion": 1,
            "definitions": {"sample": self.definition},
            "nodes": {
                "raw": {"type": "dataset.File@1"},
                "part": {"type": "table.FirstRows@1", "inputs": {"data": "raw"}},
            },
            "groups": {
                "copy": {**_group("sub"), "call": self.call},
                "sub": _group("part"),
            },
        }

    def test_only_live_steps_participate_in_execution(self):
        self.definition["versions"].append(
            {"schemaVersion": 1, "nodes": {}, "groups": {"empty": _group()}}
        )
        before = deepcopy(self.graph)
        self.assertEqual(validate_graph(self.graph), ["raw", "part"])
        self.assertEqual(before, self.graph)
        with self.assertRaisesRegex(GmlError, "target"):
            validate_graph(self.graph, target="head")
        self.call["bindings"] = {"root": "copy"}
        self.assertEqual(validate_graph(self.graph), ["raw", "part"])

    def test_definition_metadata_and_boundaries(self):
        cases = [
            (None, "definitions"),
            ({"__proto__": self.definition}, "definitions"),
            ({"sample": {**self.definition, "name": ""}}, "definitions.sample.name"),
            (
                {"sample": {**self.definition, "versions": []}},
                "definitions.sample.versions",
            ),
            ({"sample": {**self.definition, "extra": None}}, "definitions.sample"),
        ]
        for library, path in cases:
            with self.subTest(path=path), self.assertRaises(GmlError) as error:
                validate_graph({**self.graph, "definitions": library})
            self.assertEqual(error.exception.field, path)

    def test_snapshot_must_be_self_contained(self):
        cases = [
            {"definitions": {}},
            {"comments": {}},
            {"groups": {}},
            {"groups": {"root": _group("head"), "second": _group()}},
            {"groups": {"root": _group()}},
            {"groups": {"root": {**_group("head"), "call": self.call}}},
            {"nodes": {"head": self.graph["nodes"]["part"]}},
            {
                "nodes": {
                    "head": {"type": "table.FirstRows@1", "inputs": {"data": "head"}}
                }
            },
        ]
        for change in cases:
            self.definition["versions"] = [{**self.snapshot, **change}]
            with self.subTest(change=change), self.assertRaises(GmlError) as error:
                validate_graph(self.graph, draft=True)
            self.assertTrue(
                error.exception.field.startswith("definitions.sample.versions[0]")
            )
            self.assertIsNone(error.exception.node_id)

    def test_call_requires_valid_version_and_local_bindings(self):
        cases = [
            {"definition": "missing"},
            {"definition": []},
            {"version": 0},
            {"version": 2},
            {"version": True},
            {"version": 1.0},
            {"extra": "多余"},
            {"bindings": []},
            {"bindings": {}},
            {"bindings": {"root": "sub"}},
            {"bindings": {"root": "copy", "inner": "copy"}},
            {"bindings": {"root": "copy", "head": "raw"}},
            {"bindings": {"root": "copy", "head": "sub"}},
            {"bindings": {"root": "copy", "inner": "part"}},
            {"bindings": {"root": "copy", "missing": "part"}},
            {"bindings": {"root": "copy", "head": []}},
        ]
        for change in cases:
            self.graph["groups"]["copy"]["call"] = {**self.call, **change}
            with self.subTest(change=change), self.assertRaises(GmlError) as error:
                validate_graph(self.graph)
            self.assertTrue(error.exception.field.startswith("groups.copy.call"))

    def test_calls_cannot_repeat_an_ancestor_definition(self):
        self.graph["groups"]["sub"]["call"] = _call("sample", "sub")
        with self.assertRaises(GmlError) as error:
            validate_graph(self.graph)
        self.assertEqual(error.exception.field, "groups.sub.call")

    def test_cross_version_cycles_are_detected_before_instantiation(self):
        other = deepcopy(self.snapshot)
        self.graph["definitions"]["other"] = {"name": "对照", "versions": [other]}
        self.snapshot["groups"]["inner"]["call"] = _call("other", "inner")
        self.assertEqual(validate_graph(self.graph), ["raw", "part"])
        newer = deepcopy(other)
        newer["groups"]["inner"]["call"] = _call("sample", "inner")
        self.graph["definitions"]["other"]["versions"].append(newer)
        with self.assertRaises(GmlError) as error:
            validate_graph(self.graph)
        self.assertEqual(error.exception.code, "DEFINITION_CYCLE")
