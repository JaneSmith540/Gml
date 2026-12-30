"""检查画布和 Python 往返时的参数、接线与错误位置。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.nodes.catalog import specifications
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError

HEADER = "from package.runtime import steps as ml\n\n"


class PythonImportTests(unittest.TestCase):
    def test_round_trip_all_available_pieces_as_drafts(self):
        for kind, _ in specifications():
            graph = {"schemaVersion": 1, "nodes": {"node": {"type": kind}}}
            if kind.startswith("object."):
                graph["nodes"]["node"]["params"] = {"object_id": "a" * 32}
            with self.subTest(kind=kind):
                self.assertEqual(parse_python(generate_python(graph)), graph)
        self.assertEqual(parse_python(HEADER), {"schemaVersion": 1, "nodes": {}})

    def test_keep_names_layout_and_ids(self):
        nodes = {
            key: {"type": "dataset.File@1", "name": "读取样本"}
            for key in ["class", "ml", "列-1", "gml_id_a", "__name__", "K", "K", "4"]
        }
        nodes["合并"] = {
            "type": "table.Merge@1",
            "inputs": {"tables": ["列-1", "4", "列-1"]},
            "inputCount": 5,
        }
        graph = {
            "schemaVersion": 1,
            "nodes": nodes,
            "layout": {"合并": {"x": -20, "y": 31}},
        }
        self.assertEqual(parse_python(generate_python(graph), base=graph), graph)

    def test_python_edits_keep_nested_groups_after_removing_members(self):
        base = {
            "schemaVersion": 1,
            "nodes": {key: {"type": "dataset.File@1"} for key in ("a", "b", "c")},
            "groups": {
                "outer": {"name": "输入", "members": ["sub", "a"], "x": 1, "y": 2},
                "sub": {"name": "其他", "members": ["b", "inner"], "x": 3, "y": 4},
                "inner": {"name": "对照", "members": ["c"], "x": 5, "y": 6},
            },
        }
        source = generate_python(base)
        same = parse_python(source, base=base)
        self.assertEqual(same, base)
        self.assertEqual(list(same["groups"]), list(base["groups"]))
        self.assertNotIn("groups", parse_python(source))
        edited = HEADER + "a = ml.read_table(file='数据.csv')\nd = ml.first_rows(a)"
        result = parse_python(edited, base=base)
        self.assertEqual(
            result["groups"],
            {
                "outer": {"name": "输入", "members": ["sub", "a"], "x": 1, "y": 2},
                "sub": {"name": "其他", "members": ["inner"], "x": 3, "y": 4},
                "inner": {"name": "对照", "members": [], "x": 5, "y": 6},
            },
        )
        self.assertEqual(base["groups"]["inner"]["members"], ["c"])
        empty = parse_python(HEADER, base=base)
        self.assertEqual(empty["nodes"], {})
        self.assertEqual(empty["groups"]["outer"]["members"], ["sub"])
        self.assertEqual(empty["groups"]["sub"]["members"], ["inner"])
        self.assertEqual(empty["groups"]["inner"]["members"], [])
        self.assertEqual(parse_python(generate_python(empty), base=empty), empty)
        with self.assertRaisesRegex(GmlError, "outer"):
            parse_python(source + "\nouter = ml.read_table()", base=base)

    def test_model_output_survives_only_matching_training_steps(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {"fit": {"type": "table.Fit@1"}},
            "groups": {
                "g": {
                    "name": "模型",
                    "members": ["fit"],
                    "x": 0,
                    "y": 1,
                    "modelOutput": "fit.fitted",
                }
            },
        }
        self.assertEqual(parse_python(generate_python(graph), base=graph), graph)
        for source in (HEADER, HEADER + "fit = ml.read_table()"):
            changed = parse_python(source, base=graph)
            self.assertNotIn("modelOutput", changed["groups"]["g"])
        self.assertEqual(graph["groups"]["g"]["modelOutput"], "fit.fitted")

    def test_python_edits_keep_only_matching_interface_entries(self):
        source = (
            HEADER
            + "raw = ml.read_table(file='样本.csv')\n"
            + "head = ml.first_rows(raw, count=3)\n"
            + "other = ml.first_rows(raw, count=4)\n"
        )
        base = parse_python(source)
        base["groups"] = {
            "outer": {
                "name": "抽样",
                "members": ["raw", "inner"],
                "x": 1,
                "y": 2,
                "interface": {
                    "params": {"raw.file": "文件", "head.count": "样本数"},
                    "outputs": {"head.output": "样本", "other.output": None},
                },
            },
            "inner": {
                "name": "分支",
                "members": ["head", "other"],
                "x": 3,
                "y": 4,
                "interface": {"inputs": {"head.data": "数据", "other.data": None}},
            },
        }
        self.assertEqual(parse_python(generate_python(base), base=base), base)
        edited = HEADER + "raw = ml.read_table(file='新表.csv')\nhead = ml.read_table()"
        groups = parse_python(edited, base=base)["groups"]
        self.assertEqual(groups["outer"]["interface"], {"params": {"raw.file": "文件"}})
        self.assertNotIn("interface", groups["inner"])
        self.assertEqual(groups["inner"]["members"], ["head"])
        self.assertIn("head.count", base["groups"]["outer"]["interface"]["params"])

    def test_edit_preserves_only_relevant_fields(self):
        base = {
            "schemaVersion": 1,
            "nodes": {
                "table": {
                    "type": "dataset.File@1",
                    "name": "客户",
                    "params": {"file": "old.csv"},
                },
                "delete": {"type": "dataset.File@1"},
            },
            "layout": {"table": {"x": 1, "y": 2}, "delete": {"x": 5, "y": 10}},
        }
        text = (
            HEADER
            + "table = ml.read_table(file='new.csv')\nhead = ml.first_rows(table, count=2)"
        )
        graph = parse_python(text, base=base)
        self.assertEqual(graph["layout"], {"table": {"x": 1, "y": 2}})
        self.assertEqual(graph["nodes"]["table"]["name"], "客户")
        self.assertEqual(graph["nodes"]["table"]["params"]["file"], "new.csv")
        self.assertEqual(graph["nodes"]["head"]["inputs"], {"data": "table"})
        self.assertNotIn("delete", graph["nodes"])
        self.assertIn("delete", base["nodes"])

    def test_no_side_effects(self):
        with TemporaryDirectory() as folder:
            marker = Path(folder, "marker.txt")
            call = f"open({str(marker)!r}, 'w')"
            for line in (call, "a = " + call, "a = ml.read_table(file=" + call + ")"):
                with self.assertRaisesRegex(GmlError, "第 3 行"):
                    parse_python(HEADER + line)
            self.assertFalse(marker.exists())

    def test_invalid_python_or_connection_identifies_line(self):
        for line in (
            "import os",
            "a = ml.missing()",
            "a = ml.read_table(",
            "a = ml.read_table(directory='.')",
            "a = ml.first_rows(unknown)",
            "a = ml.read_table(**{})",
            "a = ml.read_table(file='x', file='y')",
            "a = ml.read_table(file={'x':1,'x':2})",
            "a = ml.read_table(file=1e999)",
            "a = ml.read_table(file=f'{1}')",
            "ml = ml.read_table()",
            "gml_id_zz = ml.read_table()",
        ):
            with self.subTest(line=line), self.assertRaisesRegex(GmlError, "第 3 行"):
                parse_python(HEADER + line)
        for line in (
            "a = ml.read_table()",
            "b = ml.first_rows(a.unknown)",
            "b = ml.first_rows(a, data=a)",
            "b = ml.first_rows(a, count=0)",
            "b = ml.first_rows([a])",
            "b = ml.first_rows(a, count=a.height)",
        ):
            with self.subTest(line=line), self.assertRaisesRegex(GmlError, "第 4 行"):
                parse_python(HEADER + "a = ml.read_table()\n" + line)

    def test_size_and_header(self):
        for text in ("", "from pathlib import Path", " " * (512 * 1024 + 1), None):
            with self.assertRaises(GmlError):
                parse_python(text)
        self.assertEqual(parse_python("\ufeff" + HEADER)["nodes"], {})

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_multi_output_and_nested_options(self):
        text = HEADER + (
            "data = ml.sklearn_dataset(dataset='make_moons', kwargs={'noise':0.2, 'shuffle':True, 'n_samples':[3,4], 'random_state':None})\n"
            "cut = ml.split_table(data, target='target')\n"
            "prep = ml.prepare_table(cut.first, other=cut.second, "
            "column_rules={'x': {'fill': 'mean', 'scaling': 'none'}})\n"
            "fit = ml.fit_table(prep.prepared, kwargs={'n_jobs':-1})\n"
            "prediction = ml.infer_table(cut.second, model=fit.fitted)\n"
            "report = ml.evaluate_table(fit.predictions)\n"
        )
        graph = parse_python(text)
        self.assertEqual(
            graph["nodes"]["prep"]["inputs"],
            {"data": "cut.first", "other": "cut.second"},
        )
        self.assertEqual(parse_python(generate_python(graph)), graph)
