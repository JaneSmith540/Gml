"""解压到仓库外，验证运行包能独立执行全部分支。"""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from package.nodes.custom import load_pieces, use_pieces
from package.runtime.bundle import build_bundle
from package.runtime.python_view import parse_python
from package.shared._error import GmlError


def _file(name):
    return {"type": "dataset.File@1", "params": {"file": name}}


def _export(key, name):
    return {
        "type": "table.Export@1",
        "inputs": {"data": key},
        "params": {"filename": name},
    }


class BundleTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.package = self.root / "解压目录"
        self.nodes = {"raw": _file("0123456789ab-样本.csv")}
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def unpack(self):
        result = build_bundle(self.graph, self.root)
        self.assertRegex(result["file"], r"^[a-f0-9]{32}\.zip$")
        with ZipFile(self.root / result["file"]) as archive:
            archive.extractall(self.package)
            return archive.namelist()

    def run_script(self, *args, success=True, script="run.py", variables=None):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"PYTHONPATH", "GML_PIECES_DIR"}
        }
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(self.package / script), *args],
            env={**env, **(variables or {})},
            cwd=self.root,
            capture_output=True,
            encoding="utf-8",
            timeout=90,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        return result.stderr

    def test_only_source_and_declarations_are_packaged(self):
        self.nodes["raw"]["comments"] = {"inline": "# 原始样本"}
        self.nodes["save"] = _export("raw", "结果.csv")
        (self.root / "私人文件.py").write_text("raise RuntimeError()", encoding="utf-8")
        (self.root / "样本.csv").write_text("x\nsecret", encoding="utf-8")
        names = self.unpack()
        docs = {
            "run.py",
            "workflow.py",
            "workflow.gml.json",
            "README.md",
            "requirements.txt",
            "LICENSE",
        }
        self.assertEqual(
            {name for name in names if not name.startswith("package/")}, docs
        )
        for name in set(names) - docs:
            self.assertTrue(name.endswith(".py"), name)
            self.assertNotRegex(name, r"test_|__pycache__|frontend|server|\.venv")
        self.assertNotIn(
            "scikit-learn", (self.package / "requirements.txt").read_text()
        )
        text = (self.package / "workflow.py").read_text(encoding="utf-8")
        self.assertIn("# 原始样本", text)
        compile(text, "workflow.py", "exec")
        self.assertEqual(
            json.loads((self.package / "workflow.gml.json").read_bytes()), self.graph
        )
        self.assertFalse((self.root / "结果.csv").exists())

    def test_all_branches_with_separate_input_and_output_directories(self):
        self.nodes.update(
            {
                "other": _file("aaaaaaaaaaaa-b.csv"),
                "left": _export("raw", "a.csv"),
                "right": _export("other", "b.csv"),
            }
        )
        self.graph["groups"] = {
            "both": {
                "name": "导出",
                "members": ["store", "right"],
                "x": 1,
                "y": 2,
                "interface": {
                    "inputs": {"left.data": "第一张表", "right.data": "第二张表"},
                    "params": {"left.filename": "样本文件名"},
                },
            },
            "store": {"name": "导出样本", "members": ["left"], "x": 3, "y": 4},
        }
        # 定义里的导出步骤没有外部接线，运行包只执行画布上的两次导出。
        snapshot = {
            "schemaVersion": 1,
            "nodes": {"save": {"type": "table.Export@1"}},
            "groups": {
                "root": {"name": "导出样本", "members": ["save"], "x": 0, "y": 0}
            },
        }
        self.graph["definitions"] = {
            "export": {"name": "导出样本", "versions": [snapshot]}
        }
        self.graph["groups"]["store"]["call"] = {
            "definition": "export",
            "version": 1,
            "bindings": {"root": "store", "save": "left"},
        }
        self.unpack()
        saved = json.loads((self.package / "workflow.gml.json").read_bytes())
        self.assertEqual(saved, self.graph)
        data = self.root / "输入"
        data.mkdir()
        (data / "样本.csv").write_bytes(b"x\n1\n")
        (data / "b.csv").write_bytes(b"x\n2\n")
        output = self.root / "结果"
        stdout = self.run_script("--data-dir", str(data), "--output-dir", str(output))
        for key in self.nodes:
            self.assertIn(key, stdout)
        self.assertEqual((output / "a.csv").read_bytes(), b"x\n1\n")
        self.assertEqual((output / "b.csv").read_bytes(), b"x\n2\n")

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_export_extracted_features_without_training(self):
        self.nodes["features"] = {
            "type": "table.ExtractFeatures@1",
            "inputs": {"data": "raw"},
            "params": {"text_column": "名称", "target": "分数"},
        }
        self.nodes["save"] = _export("features.train", "特征.csv")
        self.unpack()
        self.assertIn("scikit-learn", (self.package / "requirements.txt").read_text())
        (self.root / "样本.csv").write_text("名称,分数\n鞋,7\n帽,9\n", encoding="utf-8")
        self.run_script("--data-dir", str(self.root))
        exported = self.package / "output" / "特征.csv"
        lines = exported.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertNotIn("分数", lines[0])
        self.assertEqual(len(lines[0].split(",")), 2)

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_importance_table_with_held_out_iris_rows(self):
        self.nodes.clear()
        self.nodes.update(
            raw={"type": "dataset.Sklearn@1"},
            cut={
                "type": "table.Split@1",
                "inputs": {"data": "raw"},
                "params": {"target": "target"},
            },
            fit={"type": "table.Fit@1", "inputs": {"data": "cut.first"}},
            rank={
                "type": "table.FeatureImportance@1",
                "inputs": {"model": "fit.fitted", "data": "cut.second"},
                "params": {"method": "permutation", "repeats": 2},
            },
            save=_export("rank", "排名.csv"),
        )
        self.unpack()
        self.run_script()
        rows = (self.package / "output" / "排名.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 5)
        self.assertIn("标准差", rows[0])
        self.assertIn("置换重要性", rows[1])

    def test_text_similarity_round_trip_and_export_without_sklearn(self):
        self.nodes["compare"] = {
            "type": "table.TextSimilarity@1",
            "inputs": {"data": "raw"},
            "params": {"left_column": "原文", "right_column": "候选", "threshold": 0.5},
        }
        self.nodes["save"] = _export("compare", "匹配.csv")
        self.unpack()
        self.assertNotIn(
            "scikit-learn", (self.package / "requirements.txt").read_text()
        )
        source = (self.package / "workflow.py").read_text(encoding="utf-8")
        self.assertIn("ml.text_similarity(", source)
        self.assertEqual(parse_python(source), self.graph)
        (self.root / "样本.csv").write_text(
            "原文,候选\n甲乙丙,甲乙丁\n", encoding="utf-8"
        )
        self.run_script("--data-dir", str(self.root))
        exported = self.package / "output" / "匹配.csv"
        header, row = exported.read_text(encoding="utf-8").splitlines()
        self.assertEqual(header, "原文,候选,相似度,是否匹配")
        self.assertTrue(row.endswith(",true"))

    def test_same_original_filename_needs_distinct_files(self):
        self.nodes["other"] = _file("aaaaaaaaaaaa-样本.csv")
        self.unpack()
        data = self.package / "data"
        data.mkdir()
        (data / "样本.csv").write_bytes(b"x\n1\n")
        message = self.run_script(success=False)
        self.assertIn("0123456789ab-样本.csv", message)
        self.assertIn("aaaaaaaaaaaa-样本.csv", message)

    def test_original_filenames_follow_system_case_rules(self):
        self.nodes["raw"] = _file("0123456789ab-Data.csv")
        self.nodes["second"] = _file("aaaaaaaaaaaa-data.csv")
        self.unpack()
        data = self.package / "data"
        data.mkdir()
        (data / "Data.csv").write_bytes(b"x\n1\n")
        if Path("Data.csv") == Path("data.csv"):
            message = self.run_script(success=False)
            self.assertIn("0123456789ab-Data.csv", message)
            self.assertIn("aaaaaaaaaaaa-data.csv", message)
        else:
            (data / "data.csv").write_bytes(b"x\n2\n")
            self.run_script()

    def test_custom_code_comes_only_from_referenced_loaded_pieces(self):
        folder = self.root / "自定义拼图"
        folder.mkdir()
        source = """PIECE = {
    "id": "AddRowIndex", "version": 1, "label": "添加行号",
    "description": "按原表顺序添加一列行号。",
    "inputs": {"data": {"label": "数据表", "type": "Table"}},
    "outputs": {"output": {"label": "结果表", "type": "Table"}},
    "params": {}, "requirements": ["polars"],
}

def execute(data):
    return data.with_row_index("行号")
"""
        piece = folder / "AddRowIndex_v1.py"
        piece.write_text(source, encoding="utf-8")
        unused = source.replace("AddRowIndex", "Unused").replace("polars", "pillow")
        (folder / "Unused_v1.py").write_text(unused, encoding="utf-8")
        self.nodes["add"] = {"type": "custom.AddRowIndex@1", "inputs": {"data": "raw"}}
        self.nodes["save"] = _export("add", "result.csv")
        with use_pieces(load_pieces(folder)):
            piece.write_text("raise RuntimeError()", encoding="utf-8")
            names = self.unpack()
        self.assertEqual(
            [p for p in names if p.startswith("pieces/")], ["pieces/piece_1.py"]
        )
        requirements = (self.package / "requirements.txt").read_text().splitlines()
        self.assertIn("polars", requirements)
        self.assertNotIn("pillow", requirements)
        data = self.package / "data"
        data.mkdir()
        (data / "样本.csv").write_bytes(b"x\n7\n")
        self.run_script()
        self.assertEqual(
            (self.package / "output/result.csv").read_text(encoding="utf-8"),
            "行号,x\n0,7\n",
        )
        output = self.root / "Python 输出"
        output.mkdir()
        (data / "0123456789ab-样本.csv").write_bytes(b"x\n9\n")
        self.run_script(
            script="workflow.py",
            variables={
                "GML_DATA_DIR": str(data),
                "GML_OUTPUT_DIR": str(output),
                "GML_PIECES_DIR": str(self.package / "pieces"),
            },
        )
        self.assertEqual(
            (output / "result.csv").read_text(encoding="utf-8"), "行号,x\n0,9\n"
        )

    def test_rejects_incomplete_graph_or_paths_before_writing(self):
        for key, node in (
            ("bad", {"type": "table.Fit@1"}),
            ("bad", _file("../secret.csv")),
            ("bad", _export("raw", "D:\\result.csv")),
        ):
            with self.subTest(node=node), self.assertRaises(GmlError) as error:
                self.nodes[key] = node
                build_bundle(self.graph, self.root)
            self.assertEqual(error.exception.node_id, key)
        self.assertFalse(list(self.root.iterdir()))

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_iris_runs_without_data_or_repository(self):
        self.nodes.update(
            {
                "raw": {"type": "dataset.Sklearn@1"},
                "cut": {
                    "type": "table.Split@1",
                    "inputs": {"data": "raw"},
                    "params": {"target": "target"},
                },
                "prep": {
                    "type": "table.Prepare@1",
                    "inputs": {"data": "cut.first", "other": "cut.second"},
                },
                "tree": {
                    "type": "model.Define@1",
                    "params": {"algorithm": "tree", "max_depth": 3},
                },
                "fit": {
                    "type": "table.Fit@1",
                    "inputs": {"data": "prep", "definition": "tree"},
                    "params": {"task": "multiclass"},
                },
                "report": {
                    "type": "table.Evaluate@1",
                    "inputs": {"data": "fit.predictions"},
                },
            }
        )
        self.unpack()
        self.assertIn("scikit-learn", (self.package / "requirements.txt").read_text())
        stdout = self.run_script()
        self.assertIn("准确率", stdout)
        self.assertIn("宏平均 F1", stdout)
        self.assertIn("DecisionTreeClassifier", stdout)
        self.assertIn("未训练", stdout)
