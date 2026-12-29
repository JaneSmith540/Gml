"""复用工作流结果时，只计算改动涉及的目标依赖。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import WorkflowSession, run
from package.shared._error import NodeError


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "样本.csv"
        self.source.write_text("分数\n7\n9\n", encoding="utf-8")
        self.session = WorkflowSession(directory=self.root, output_directory=self.root)
        self.pairs = [["分数", "score"]]
        self.nodes = {
            "raw": {"type": "dataset.File@1", "params": {"file": self.source.name}},
            "pick": {
                "type": "table.SelectColumns@1",
                "inputs": {"data": "raw"},
                "params": {"columns": {"pairs": self.pairs}},
            },
            "head": {"type": "table.FirstRows@1", "inputs": {"data": "pick"}},
            "profile": {"type": "table.Profile@1", "inputs": {"data": "raw"}},
        }
        self.graph = {"schemaVersion": 1, "nodes": self.nodes}

    def test_nested_groups_keep_runtime_values_and_cache(self):
        result = self.session.run(self.graph, target="head")
        self.graph["groups"] = {
            "outer": {"name": "预览", "members": ["inner", "head"], "x": 5, "y": 6},
            "inner": {"name": "改名", "members": ["pick"], "x": 7, "y": 8},
        }
        self.assertIs(self.session.run(self.graph, target="head"), result)
        self.assertEqual(self.session.executed, [])
        self.assertEqual(self.session.reused, ["raw", "pick", "head"])
        self.graph["groups"]["outer"]["interface"] = {
            "inputs": {"pick.data": "原始表格"},
            "outputs": {"head.output": "样本表"},
            "params": {"head.count": "样本数"},
        }
        self.assertIs(self.session.run(self.graph, target="head"), result)
        self.assertEqual(self.session.executed, [])
        # 不依赖缓存时，跨层连线也应得到同样的执行结果。
        self.assertTrue(
            run(self.graph, target="head", directory=self.root).equals(result)
        )
        self.assertEqual(
            self.session.cached_columns(self.graph, "head")["columns"], ["score"]
        )
        self.pairs[0][1] = "新列"
        self.assertEqual(self.session.run(self.graph, target="head").columns, ["新列"])
        self.assertEqual(self.session.executed, ["pick", "head"])

    def test_column_hints_do_not_run_or_reuse_stale_data(self):
        from package.runtime.column_hints import infer_columns

        def hints(target):
            return infer_columns(self.graph, target, self.root)

        self.assertEqual(hints("head")["columns"], ["score"])
        self.session.run(self.graph, target="head")
        self.assertEqual(
            self.session.cached_columns(self.graph, "head")["columns"], ["score"]
        )
        self.pairs[0][1] = "新列"
        self.assertIsNone(self.session.cached_columns(self.graph, "head"))
        self.assertEqual(hints("head")["columns"], ["新列"])
        self.source.write_text("编号,分数\n1,10\n", encoding="utf-8")
        self.assertIsNone(self.session.cached_columns(self.graph, "raw"))
        self.assertEqual(hints("raw")["columns"], ["编号", "分数"])
        for kind in (
            "table.Export@1",
            "table.Fit@1",
            "custom.Example@1",
            "table.Expression@1",
        ):
            self.nodes["end"] = {"type": kind, "inputs": {"data": "raw"}}
            self.assertIsNone(hints("end"))
        self.nodes["raw"] = {
            "type": "dataset.Sklearn@1",
            "params": {"dataset": "fetch_openml"},
        }
        self.assertIsNone(hints("raw"))

    def test_similarity_hints_keep_target_and_add_two_columns(self):
        from package.runtime.column_hints import infer_columns

        self.source.write_text("原文,候选,分数\n甲,乙,0\n", encoding="utf-8")
        self.nodes["cut"] = {
            "type": "table.Split@1",
            "inputs": {"data": "raw"},
            "params": {"target": "分数"},
        }
        self.nodes["compare"] = {
            "type": "table.TextSimilarity@1",
            "inputs": {"data": "cut.first"},
            "params": {"left_column": "原文", "right_column": "候选"},
        }
        hints = infer_columns(self.graph, "compare", self.root)
        self.assertEqual(
            hints["columns"], ["原文", "候选", "分数", "相似度", "是否匹配"]
        )
        self.assertEqual(hints["defaultTarget"], "分数")
        self.source.write_text("原文,候选,分数,相似度\n", encoding="utf-8")
        self.assertIsNone(infer_columns(self.graph, "compare", self.root))

    def test_extraction_hints_keep_target_only_on_prepared_output(self):
        from package.runtime.column_hints import infer_columns

        self.source.write_text("名称,分数\n鞋,7\n帽,9\n", encoding="utf-8")
        self.nodes["cut"] = {
            "type": "table.Split@1",
            "inputs": {"data": "raw"},
            "params": {"target": "分数"},
        }
        self.nodes["features"] = {
            "type": "table.ExtractFeatures@1",
            "inputs": {"data": "cut.first"},
            "params": {"text_column": "名称"},
        }
        self.nodes["prep"] = {
            "type": "table.Prepare@1",
            "inputs": {"data": "features.prepared"},
        }
        for ref in ("features", "features.prepared", "prep"):
            with self.subTest(ref=ref):
                self.assertEqual(
                    infer_columns(self.graph, ref, self.root)["target"], "分数"
                )
        for ref in ("features.train", "features.rules", "prep.rules"):
            with self.subTest(ref=ref):
                self.assertIsNone(infer_columns(self.graph, ref, self.root))

    def test_changes_recompute_just_the_affected_branch(self):
        profile = self.session.run(self.graph, target="profile")
        first = self.session.run(self.graph, target="head")
        self.assertEqual(self.session.executed, ["pick", "head"])
        self.assertEqual(self.session.reused, ["raw"])
        self.graph["layout"] = {"pick": {"x": 8, "y": 3}}
        self.nodes["raw"]["name"] = "原始表"
        self.assertIs(self.session.run(self.graph, target="head"), first)
        self.assertEqual(self.session.executed, [])
        self.pairs[0][1] = "成绩"
        self.assertEqual(self.session.run(self.graph, target="head").columns, ["成绩"])
        self.assertEqual(self.session.executed, ["pick", "head"])
        self.assertIs(self.session.run(self.graph, target="profile"), profile)
        self.assertEqual(self.session.reused, ["raw", "profile"])

    def test_file_change_invalidates_unvisited_descendants(self):
        self.session.run(self.graph, target="head")
        self.source.write_text("分数\n101\n", encoding="utf-8")
        self.session.run(self.graph, target="profile")
        self.assertEqual(self.session.executed, ["raw", "profile"])
        result = self.session.run(self.graph, target="head")
        self.assertEqual(self.session.executed, ["pick", "head"])
        self.assertEqual(result.rows(), [(101,)])
        self.source.unlink()
        with self.assertRaises(NodeError) as caught:
            self.session.run(self.graph, target="head")
        self.assertEqual(
            (caught.exception.node_id, caught.exception.code), ("raw", "FILE_NOT_FOUND")
        )

    def test_bad_run_keeps_successful_results_and_checks_connections(self):
        first = self.session.run(self.graph, target="head")
        self.pairs[0][0] = "找不到这一列"
        with self.assertRaises(NodeError):
            self.session.run(self.graph, target="head")
        self.pairs[0][0] = "分数"
        self.nodes["head"]["inputs"]["data"] = "pick.missing"
        with self.assertRaises(NodeError) as caught:
            self.session.run(self.graph, target="head")
        self.assertEqual(caught.exception.code, "UNKNOWN_OUTPUT")
        self.assertEqual(self.session.executed, [])
        self.nodes["head"]["inputs"]["data"] = "pick"
        self.assertIs(self.session.run(self.graph, target="head"), first)

    def test_deletion_and_clear_release_results(self):
        first = self.session.run(self.graph, target="head")
        node = self.nodes.pop("head")
        self.session.run(self.graph, target="raw")
        self.nodes["head"] = node
        self.assertIsNot(self.session.run(self.graph, target="head"), first)
        self.assertEqual(self.session.executed, ["head"])
        self.session.clear()
        self.session.run(self.graph, target="head")
        self.assertEqual(self.session.executed, ["raw", "pick", "head"])
        self.assertEqual(self.session.reused, [])
        self.assertIsNot(run(self.graph, target="head", directory=self.root), first)

    def test_export_always_runs(self):
        self.nodes["save"] = {
            "type": "table.Export@1",
            "inputs": {"data": "raw"},
            "params": {"filename": "结果.csv"},
        }
        for _ in range(2):
            self.session.run(self.graph, target="save")
            self.assertIn("save", self.session.executed)
            (self.root / "结果.csv").unlink()

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_log_separates_reused_training_from_first_prediction(self):
        graph = {
            "schemaVersion": 1,
            "nodes": {
                "raw": {
                    "type": "dataset.Sklearn@1",
                    "params": {"dataset": "load_iris"},
                },
                "fit": {"type": "table.Fit@1", "inputs": {"data": "raw"}},
            },
        }
        self.session.run(graph, target="fit")
        self.assertIsNone(self.session.cached_columns(graph, "fit.predictions"))
        predictions = self.session.run(graph, target="fit.predictions")
        self.assertEqual(
            self.session.cached_columns(graph, "fit.predictions")["columns"],
            predictions.columns,
        )
        self.assertEqual(self.session.executed, ["fit.predictions"])
        self.assertEqual(self.session.reused, ["raw", "fit"])
        self.assertIs(self.session.run(graph, target="fit.predictions"), predictions)
        self.assertEqual(self.session.executed, [])
        self.assertEqual(self.session.reused, ["raw", "fit", "fit.predictions"])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_switching_output_does_not_sample_or_split_again(self):
        self.nodes["raw"] = {
            "type": "dataset.Sklearn@1",
            "params": {"dataset": "make_moons"},
        }
        self.nodes["cut"] = {"type": "table.Split@1", "inputs": {"data": "raw"}}
        self.nodes["head"]["inputs"]["data"] = "cut.first"
        cut = self.session.run(self.graph, target="cut")
        self.assertIs(self.session.run(self.graph, target="cut.second"), cut.second)
        self.assertEqual(self.session.reused, ["raw", "cut"])
        self.session.run(self.graph, target="head")
        self.nodes["head"]["inputs"]["data"] = "cut.second"
        head = self.session.run(self.graph, target="head")
        self.assertEqual(self.session.executed, ["head"])
        self.assertTrue(head.equals(cut.second.head(10)))
