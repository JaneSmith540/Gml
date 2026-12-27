"""两次调用共用定义，各自接线、修改参数和保留运行结果。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import WorkflowSession
from package.runtime.python_view import generate_python, parse_python


def _group(member, **fields):
    return {"name": "抽样", "members": [member], "x": 1, "y": 2, **fields}


class GroupCallTests(unittest.TestCase):
    def setUp(self):
        snapshot = {
            "schemaVersion": 1,
            "nodes": {"sample": {"type": "table.FirstRows@1"}},
            "groups": {
                "root": _group(
                    "sample", interface={"params": {"sample.count": "样本数"}}
                )
            },
        }
        self.graph = {
            "schemaVersion": 1,
            "definitions": {"d": {"name": "抽样", "versions": [snapshot]}},
            "nodes": {
                "raw": {"type": "dataset.File@1", "params": {"file": "样本.csv"}}
            },
            "groups": {},
        }
        for name, count in (("a", 1), ("b", 2)):
            node = "head_" + name
            self.graph["nodes"][node] = {
                "type": "table.FirstRows@1",
                "inputs": {"data": "raw"},
                "params": {"count": count},
            }
            self.graph["groups"][name] = _group(
                node,
                call={
                    "definition": "d",
                    "version": 1,
                    "bindings": {"root": name, "sample": node},
                },
                interface={"params": {node + ".count": "样本数"}},
            )

    def test_python_changes_only_edit_the_current_call(self):
        source = generate_python(self.graph)
        self.assertEqual(source.count("ml.first_rows("), 2)
        self.assertEqual(parse_python(source, base=self.graph), self.graph)
        before = deepcopy(self.graph)
        edited = parse_python(source.replace("count=1", "count=3"), base=self.graph)
        self.assertEqual(edited["nodes"]["head_a"]["params"]["count"], 3)
        self.assertEqual(edited["nodes"]["head_b"]["params"]["count"], 2)
        self.assertEqual(edited["definitions"], self.graph["definitions"])
        # 删除和更换类型后，旧的参数名和成员 ID 均不能用于定位新拼图。
        edited = parse_python(
            "from package.runtime import steps as ml\nhead_a = ml.read_table()\n",
            base=self.graph,
        )
        for key, group in edited["groups"].items():
            self.assertEqual(group["call"]["bindings"], {"root": key})
            self.assertNotIn("interface", group)
        self.assertEqual(edited["definitions"], self.graph["definitions"])
        self.assertEqual(self.graph, before)

    def test_only_the_modified_call_and_its_downstream_run_again(self):
        for key in ("a", "b"):
            self.graph["nodes"]["after_" + key] = {
                "type": "table.FirstRows@1",
                "inputs": {"data": "head_" + key},
            }
        with TemporaryDirectory() as folder:
            Path(folder, "样本.csv").write_text("分数\n7\n9\n11\n", encoding="utf-8")
            session = WorkflowSession(directory=folder)
            first = session.run_all(self.graph)
            self.assertEqual(first["after_a"].height, 1)
            self.assertEqual(first["after_b"].height, 2)
            self.graph["nodes"]["head_a"]["params"]["count"] = 3
            second = session.run_all(self.graph)
            self.assertEqual(second["after_a"].height, 3)
            self.assertIs(second["after_b"], first["after_b"])
            self.assertEqual(session.executed, ["head_a", "after_a"])
