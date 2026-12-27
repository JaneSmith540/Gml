"""镜像按固定对象 ID 取值，不执行来源步骤，也不能把访问路径写入工作流。"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import polars as pl

from package.runtime import steps as ml
from package.runtime.bundle import build_bundle
from package.runtime.engine import WorkflowSession, run
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError


def _mirror(kind, key):
    return {"type": f"object.{kind}@1", "params": {"object_id": key}}


def _graph(**nodes):
    return {"schemaVersion": 1, "nodes": nodes}


class MirrorEngineTests(unittest.TestCase):
    def test_data_aliases_share_one_read_and_switch_independently(self):
        a, b = "a" * 32, "b" * 32
        objects = {a: pl.DataFrame({"列": [7]}), b: pl.DataFrame({"列": [9]})}
        read = Mock(side_effect=lambda kind, key: objects[key])
        session = WorkflowSession(object_reader=read)
        graph = _graph(left=_mirror("Data", a), right=_mirror("Data", a))
        for key in ("left", "right"):
            graph["nodes"][key + "_head"] = {
                "type": "table.FirstRows@1",
                "inputs": {"data": key},
            }
        first = session.run_all(graph)
        read.assert_called_once_with("data", a)
        self.assertIs(first["left"], first["right"])
        self.assertIs(first["left_head"], session.last_values["left_head"])
        graph["nodes"]["left"] = _mirror("Data", b)
        second = session.run_all(graph)
        self.assertEqual(second["left_head"].item(), 9)
        self.assertIs(second["right_head"], first["right_head"])
        self.assertEqual(session.executed, ["left", "left_head"])
        session.columns(graph, target="right_head")
        self.assertEqual(session.last_values, {})
        session.run(graph, target="right_head")
        self.assertEqual(list(session.last_values), ["right", "right_head"])
        self.assertIs(session.last_values["right"], first["right"])

    def test_missing_object_stops_plan_before_writing_even_with_cache(self):
        frame = pl.DataFrame({"列": [1]})
        read = Mock(return_value=frame)
        graph = _graph(old=_mirror("Data", "a" * 32))
        with TemporaryDirectory() as folder:
            session = WorkflowSession(output_directory=folder, object_reader=read)
            session.run(graph, target="old")
            graph["nodes"].update(
                new=_mirror("Data", "b" * 32),
                save={
                    "type": "table.Export@1",
                    "inputs": {"data": "new"},
                    "params": {"filename": "结果.csv"},
                },
            )
            read.side_effect = lambda kind, key: frame if key == "b" * 32 else None
            self.assertIs(session.run(graph, target="new"), frame)
            with self.assertRaises(GmlError) as failure:
                session.run_all(graph)
            self.assertEqual(failure.exception.node_id, "old")
            self.assertEqual(session.executed, [])
            self.assertEqual(session.last_values, {})
            self.assertEqual(list(Path(folder).iterdir()), [])

    @unittest.skipUnless(find_spec("sklearn"), "需要 sklearn 可选依赖")
    def test_model_alias_predicts_without_triggering_training_or_validation(self):
        graph = _graph(
            raw={"type": "dataset.Sklearn@1"},
            fit={"type": "table.Fit@1", "inputs": {"data": "raw"}},
        )
        session = WorkflowSession()
        fitted = session.run(graph, target="fit.fitted")
        training = session.last_values["fit"]
        self.assertIs(training.fitted, fitted)
        self.assertNotIn("predictions", vars(training))
        raw = session.last_values["raw"]
        graph = _graph(
            table=_mirror("Data", "b" * 32),
            model=_mirror("Model", "a" * 32),
            predict={
                "type": "table.Infer@1",
                "inputs": {"data": "table", "model": "model"},
            },
        )
        read = Mock(side_effect=lambda kind, key: fitted if kind == "model" else raw)
        session = WorkflowSession(object_reader=read)
        with patch("package.nodes.catalog.fit_table") as train:
            result = session.run(graph, target="predict")
            train.assert_not_called()
        self.assertEqual(result.height, raw.height)
        self.assertNotIn("predictions", vars(training))

    def test_python_preserves_references_and_rejects_invalid_ids(self):
        key = "f" * 32
        graph = _graph(data=_mirror("Data", key), model=_mirror("Model", key))
        source = generate_python(graph)
        self.assertEqual(parse_python(source), graph)
        with self.assertRaisesRegex(GmlError, "对象 ID"):
            parse_python("from package.runtime import steps as ml\na = ml.data_object()")
        with self.assertRaisesRegex(GmlError, "原工作台"):
            ml.model_object(object_id=key)
        with self.assertRaisesRegex(GmlError, "原工作台"):
            run(graph, target="data")
        read = Mock(return_value=pl.DataFrame())
        session = WorkflowSession(object_reader=read)
        for value in ("../模型", "A" * 32, "abc", 10, None):
            graph["nodes"]["data"] = _mirror("Data", value)
            with self.assertRaisesRegex(GmlError, "对象 ID"):
                session.run(graph, target="data")
            with self.assertRaisesRegex(GmlError, "对象 ID"):
                generate_python(graph)
        read.assert_not_called()
        with self.assertRaisesRegex(GmlError, "无法读取"):
            session.run(graph, target="model")

    def test_bundle_rejects_only_active_references(self):
        first, second = "a" * 32, "b" * 32
        graph = _graph(data=_mirror("Data", first), model=_mirror("Model", second))
        with TemporaryDirectory() as folder:
            with self.assertRaises(GmlError) as failure:
                build_bundle(graph, folder)
            self.assertEqual(
                failure.exception.details["references"],
                {"data": first, "model": second},
            )
            self.assertEqual(list(Path(folder).iterdir()), [])
            graph["groups"] = {
                "root": {"name": "预测", "x": 0, "y": 0, "members": ["data", "model"]}
            }
            active = _graph(raw={"type": "dataset.File@1", "params": {"file": "a.csv"}})
            active["definitions"] = {"pred": {"name": "预测", "versions": [graph]}}
            self.assertTrue(
                (Path(folder) / build_bundle(active, folder)["file"]).is_file()
            )
