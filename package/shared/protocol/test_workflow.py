"""不启动服务或内核，只用标准库检查工作流 JSON。"""

import json
import unittest
from copy import deepcopy
from graphlib import CycleError

from package.shared._error import GmlError
from package.shared.protocol.workflow import (
    MAX_GRAPH_BYTES,
    check_graph_size,
    decode,
    group_output_public,
    ref_id,
    validate_graph,
)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        # 故意把下游写在前面。排序只需要知道引用关系，不需要安装拼图。
        self.graph = {
            "schemaVersion": 1,
            "nodes": {
                "特征": {
                    "type": "table.Prepare@1",
                    "inputs": {"data": "split.first", "other": "split.second"},
                },
                "split": {"type": "table.Split@1", "inputs": {"data": "source"}},
                "source": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
            },
            "layout": {"source": {"x": 120.5, "y": -24}},
        }

    def test_read_and_order_without_modifying_the_graph(self):
        raw = json.dumps(self.graph, ensure_ascii=False, indent=2)
        for data in (raw, raw.encode("utf-8")):
            graph = decode(data)
            check_graph_size(graph)
            self.assertEqual(validate_graph(graph), ["source", "split", "特征"])
            self.assertEqual(graph, self.graph)
            self.assertEqual(list(graph["nodes"]), ["特征", "split", "source"])

    def test_parallel_inputs_and_custom_node_need_no_registry(self):
        self.assertEqual(ref_id("split.first"), "split")
        self.assertEqual(ref_id("source"), "source")
        nodes = {
            "汇总": {
                "type": "table.Merge@1",
                "inputCount": 3,
                "inputs": {"data": "模型一.预测", "other": "模型二.预测"},
            },
            "模型二": {"type": "custom.Model@2", "inputs": {"data": "原表"}},
            "模型一": {"type": "custom.Model@1", "inputs": {"data": "原表"}},
            "原表": {"type": "dataset.File@1"},
        }
        order = validate_graph({"schemaVersion": 1, "nodes": nodes})
        self.assertEqual(order[0], "原表")
        self.assertCountEqual(order[1:-1], ["模型一", "模型二"])
        self.assertEqual(order[-1], "汇总")

    def test_input_list_reports_the_invalid_reference(self):
        refs = ["split.second", "source", "split.first"]
        self.graph["nodes"]["特征"]["inputs"] = {"tables": refs}
        self.assertEqual(validate_graph(self.graph), ["source", "split", "特征"])
        self.assertEqual(refs, ["split.second", "source", "split.first"])
        for bad in ("missing", ["source"], "split.invalid.port", None):
            refs[1] = bad
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, r"特征\.tables\[1\]"),
            ):
                validate_graph(self.graph)
        refs[1] = "特征"
        with self.assertRaisesRegex(ValueError, "循环"):
            validate_graph(self.graph)

    def test_reject_duplicate_keys_and_invalid_json(self):
        cases = (
            ('{"a": {"data": 1, "data": 2}}', "字段 data 重复"),
            ('{"a": 1, "\\u0061": 2}', "字段 a 重复"),
            ('{\n"字段":}', "第 2 行第 6 列"),
            (b'"\xff"', "UTF-8"),
            ("NaN", "有限数字"),
            ("Infinity", "有限数字"),
            ("-Infinity", "有限数字"),
            ('{"params": {"rate": 1e999}}', "有限数字"),
        )
        for raw, message in cases:
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, message):
                decode(raw)
        self.assertEqual(decode('[{"a": 1}, {"a": 2}]'), [{"a": 1}, {"a": 2}])

    def test_deep_nesting_has_a_readable_error(self):
        with self.assertRaisesRegex(ValueError, "嵌套层数过多"):
            decode("[" * 2000 + "]" * 2000)
        value = []
        for _ in range(2000):
            value = [value]
        with self.assertRaisesRegex(ValueError, "嵌套层数过多"):
            check_graph_size(value)

    def test_json_error_exposes_location_without_source_text(self):
        raw = '{"私有内容": 123,\n"字段":}'
        with self.assertRaises(GmlError) as caught:
            decode(raw)
        report = caught.exception.to_dict()
        self.assertEqual(report["code"], "JSON_SYNTAX")
        self.assertEqual(report["details"], {"line": 2, "column": 6})
        self.assertNotIn("私有内容", json.dumps(report, ensure_ascii=False))
        self.assertIsInstance(caught.exception.__cause__, json.JSONDecodeError)

    def test_non_json_parameter_keeps_original_cause(self):
        self.graph["nodes"]["source"]["params"]["bad"] = object()
        with self.assertRaises(GmlError) as caught:
            check_graph_size(self.graph)
        self.assertEqual(caught.exception.code, "JSON_UNSUPPORTED_VALUE")
        self.assertIsInstance(caught.exception.__cause__, TypeError)

    def test_size_limit_counts_compact_utf8_bytes(self):
        params = self.graph["nodes"]["source"]["params"]
        params["padding"] = ""
        compact = json.dumps(self.graph, ensure_ascii=False, separators=(",", ":"))
        params["padding"] = "a" * (MAX_GRAPH_BYTES - len(compact.encode("utf-8")))
        padded = json.dumps(self.graph, indent=2)
        self.assertGreater(len(padded), MAX_GRAPH_BYTES)
        check_graph_size(decode(padded))
        params["padding"] += "列"
        with self.assertRaisesRegex(ValueError, "256 KiB.*source") as caught:
            check_graph_size(self.graph)
        report = caught.exception.to_dict()
        self.assertEqual(report["nodeId"], "source")
        self.assertEqual(report["details"]["sizeBytes"], MAX_GRAPH_BYTES + 3)

    def test_draft_version_target_and_node_count(self):
        empty = {"schemaVersion": 1, "nodes": {}}
        self.assertEqual(validate_graph(empty, draft=True), [])
        with self.assertRaisesRegex(ValueError, "工作流为空"):
            validate_graph(empty)
        for version in (True, 1.0, "1", 2):
            with (
                self.subTest(version=version),
                self.assertRaisesRegex(ValueError, "schemaVersion"),
            ):
                validate_graph({**self.graph, "schemaVersion": version})
        with self.assertRaisesRegex(ValueError, "target"):
            validate_graph(self.graph, target="不存在")
        with self.assertRaises(GmlError) as caught:
            validate_graph(self.graph, target=[])
        self.assertEqual(caught.exception.code, "INVALID_TARGET")
        nodes = {f"n{i}": {"type": "dataset.File@1"} for i in range(256)}
        self.assertEqual(len(validate_graph({**empty, "nodes": nodes})), 256)
        nodes["extra"] = {"type": "dataset.File@1"}
        with self.assertRaisesRegex(ValueError, "256 块"):
            validate_graph({**empty, "nodes": nodes}, draft=True)

    def test_groups_do_not_add_execution_steps_or_change_dependencies(self):
        order = validate_graph(self.graph)
        groups = {
            "外层": {"name": "准备", "members": ["内层", "特征"], "x": 1.5, "y": -5},
            "内层": {"name": "划分", "members": ["split"], "x": 3, "y": 6},
        }
        graph = {**self.graph, "groups": groups}
        self.assertEqual(validate_graph(graph), order)
        self.assertEqual(validate_graph(graph, target="split"), order)
        with self.assertRaisesRegex(GmlError, "target"):
            validate_graph(graph, target="外层")
        graph["nodes"]["特征"]["inputs"]["data"] = "内层"
        with self.assertRaisesRegex(GmlError, "不存在"):
            validate_graph(graph)

    def test_nested_empty_groups_are_editable_without_adding_execution_steps(self):
        groups = {
            "外层": {"name": "准备", "members": ["内层"], "x": 1, "y": 2},
            "内层": {"name": "划分", "members": [], "x": 3, "y": 4},
        }
        draft = {"schemaVersion": 1, "nodes": {}, "groups": groups}
        self.assertEqual(validate_graph(draft, draft=True), [])
        with self.assertRaisesRegex(GmlError, "工作流为空"):
            validate_graph(draft)
        self.assertEqual(
            validate_graph({**self.graph, "groups": groups}), validate_graph(self.graph)
        )

    def test_model_output_is_a_public_training_result(self):
        groups = {
            "outer": {
                "name": "分类器",
                "members": ["inner"],
                "x": 1,
                "y": 2,
                "modelOutput": "fit.fitted",
            },
            "inner": {"name": "步骤", "members": ["fit", "infer"], "x": 0, "y": 0},
        }
        nodes = {
            "fit": {"type": "table.Fit@1"},
            "infer": {"type": "table.Infer@1", "inputs": {"model": "fit"}},
            "other": {"type": "table.Fit@1"},
        }
        graph = {"schemaVersion": 1, "groups": groups, "nodes": nodes}
        with self.assertRaisesRegex(GmlError, "公开"):
            validate_graph(graph)
        groups["inner"]["interface"] = {"outputs": {"fit.fitted": "模型"}}
        validate_graph(graph)
        groups["inner"]["interface"]["outputs"]["fit.fitted"] = None
        with self.assertRaisesRegex(GmlError, "公开"):
            validate_graph(graph)
        del groups["inner"]["interface"]
        groups["inner"]["modelOutput"] = "fit.fitted"
        validate_graph(graph)
        for ref in ("fit.predictions", "other.fitted", "infer.fitted", "fit", [], None):
            groups["outer"]["modelOutput"] = ref
            with self.subTest(ref=ref), self.assertRaises(GmlError) as caught:
                validate_graph(graph)
            self.assertEqual(caught.exception.field, "groups.outer.modelOutput")

    def test_public_output_follows_predict_and_multiple_inputs(self):
        groups = {
            "g": {
                "name": "预测",
                "members": ["raw", "fit", "pred", "join"],
                "x": 0,
                "y": 0,
            }
        }
        nodes = {
            "raw": {"type": "dataset.File@1"},
            "fit": {"type": "table.Fit@1"},
            "pred": {"type": "table.Predict@1", "inputs": {"data": "fit.fitted"}},
            "join": {"type": "table.Merge@1", "inputs": {"tables": ["raw", "pred"]}},
        }
        self.assertFalse(group_output_public("g", "raw.output", groups, nodes))
        self.assertFalse(group_output_public("g", "fit.predictions", groups, nodes))
        self.assertTrue(group_output_public("g", "fit.fitted", groups, nodes))
        nodes["after"] = {"type": "table.FirstRows@1", "inputs": {"data": "raw"}}
        self.assertTrue(group_output_public("g", "raw.output", groups, nodes))

    def test_interface_references_only_descendant_pieces(self):
        groups = {
            "outer": {"name": "预处理", "members": ["inner", "特征"], "x": 0, "y": 0},
            "inner": {"name": "划分", "members": ["split"], "x": 1, "y": 1},
        }
        graph = {**self.graph, "groups": groups}
        groups["outer"]["interface"] = {
            "inputs": {"split.data": "训练数据", "特征.other": None},
            "outputs": {"特征.prepared": "特征表", "特征.rules": None},
            "params": {"split.seed": "随机种子"},
        }
        self.assertEqual(validate_graph(graph), validate_graph(self.graph))
        cases = [
            None,
            {"extra": {}},
            {"inputs": []},
            {"outputs": {"inner.output": "不能引用组合"}},
            {"inputs": {"source.data": None}},
            {"inputs": {"missing.data": "不存在"}},
            {"inputs": {"split": "缺少字段名"}},
            {"inputs": {"split.": "空字段"}},
            {"params": {"split.seed.extra": "多余的点"}},
            {"outputs": {"split.first:0": "不应有序号"}},
            {"params": {"split.seed:0": "不应有序号"}},
            {"params": {"split.seed": None}},
            {"inputs": {"split.data": " "}},
            {"inputs": {"split.data": True}},
            {"outputs": {"split.first": "名" * 41}},
            {"outputs": {"split.first": "第一张表\n"}},
        ]
        for interface in cases:
            groups["outer"]["interface"] = interface
            with self.subTest(interface=interface):
                with self.assertRaises(GmlError) as caught:
                    validate_graph(graph, draft=True)
                self.assertTrue(
                    caught.exception.field.startswith("groups.outer.interface")
                )

    def test_group_interface_multi_input_indices(self):
        group = {"name": "合并", "members": ["merge"], "x": 0, "y": 0}
        graph = {
            "schemaVersion": 1,
            "nodes": {"merge": {"type": "table.Merge@1"}},
            "groups": {"g": group},
        }
        group["interface"] = {
            "inputs": {"merge.tables:0": "左表", "merge.tables:1": "右表"}
        }
        self.assertEqual(validate_graph(graph, draft=True), ["merge"])
        for suffix in ("", "-1", "01", "２", "1:2", "9007199254740992", "9" * 5000):
            ref = "merge.tables:" + suffix
            group["interface"] = {"inputs": {ref: "输入"}}
            with self.subTest(suffix=suffix):
                with self.assertRaises(GmlError) as caught:
                    validate_graph(graph, draft=True)
                self.assertEqual(
                    caught.exception.field, "groups.g.interface.inputs." + ref
                )

    def test_group_structure_and_membership(self):
        group = {"name": "准备", "members": ["source"], "x": 10, "y": 20}
        cases = [
            (None, "groups"),
            ({"source": group}, "groups.source"),
            ({"__proto__": group}, "groups"),
            ({"a.b": group}, "groups"),
            ({"g": {**group, "extra": 1}}, "groups.g"),
            ({"g": {**group, "name": "   "}}, "groups.g.name"),
            ({"g": {**group, "name": "名" * 41}}, "groups.g.name"),
            ({"g": {**group, "x": False}}, "groups.g.x"),
            ({"g": {**group, "y": -1000001}}, "groups.g.y"),
            ({"g": {**group, "members": None}}, "groups.g.members"),
            ({"g": {**group, "members": "split"}}, "groups.g.members"),
            ({"g": {**group, "members": [["split"]]}}, "groups.g.members[0]"),
            ({"g": {**group, "members": ["missing"]}}, "groups.g.members[0]"),
            ({"g": {**group, "members": ["split", "split"]}}, "groups.g.members[1]"),
            ({"g": group, "h": group}, "groups.h.members[0]"),
        ]
        for omitted in group:
            incomplete = group.copy()
            del incomplete[omitted]
            cases.append(({"g": incomplete}, "groups.g." + omitted))
        for groups, path in cases:
            with self.subTest(groups=groups):
                with self.assertRaises(GmlError) as caught:
                    validate_graph({**self.graph, "groups": groups}, draft=True)
                self.assertEqual(caught.exception.field, path)

    def test_group_cycles_and_limit_are_independent_of_execution(self):
        group = {"name": "组合", "members": ["source"], "x": 0, "y": 0}
        for count in (1, 2, 256):
            groups = {"g0": group.copy()}
            for i in range(1, count):
                groups[f"g{i}"] = {**group, "members": [f"g{i - 1}"]}
            graph = {**self.graph, "groups": groups}
            self.assertEqual(validate_graph(graph), ["source", "split", "特征"])
            groups["g0"]["members"] = [f"g{count - 1}"]
            with self.assertRaises(GmlError) as caught:
                validate_graph(graph)
            self.assertEqual(caught.exception.code, "GROUP_CYCLE")
        groups["g256"] = group
        with self.assertRaisesRegex(GmlError, "256 个组合拼图"):
            validate_graph(graph)

    def test_reject_invalid_fields_and_coordinates(self):
        for path, value, message in (
            ("extra", {}, "未知字段"),
            ("nodes", [], "nodes 必须是对象"),
            ("nodes.split.name", "  ", "split.name"),
            ("nodes.split.type", None, "split.type"),
            ("nodes.split.type", "  ", "split.type"),
            ("nodes.split.inputCount", -1, "split.inputCount"),
            ("nodes.split.inputCount", True, "split.inputCount"),
            ("nodes.split.params", [], "split.params"),
            ("nodes.split.inputs", None, "split.inputs"),
            ("layout.unknown", {}, "layout 有未知字段"),
            ("layout.source.x", True, "layout.source.x"),
            ("layout.source.y", float("inf"), "layout.source.y"),
            ("layout.source.x", -1000001, "layout.source.x"),
        ):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                graph = deepcopy(self.graph)
                obj = graph
                *parents, field = path.split(".")
                for key in parents:
                    obj = obj[key]
                obj[field] = value
                validate_graph(graph)

    def test_reject_invalid_ids_and_references(self):
        for key in ("", "a.b", "a" * 65, "__proto__", "constructor", "prototype"):
            graph = {"schemaVersion": 1, "nodes": {key: {"type": "dataset.File@1"}}}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "ID"):
                validate_graph(graph)
        for ref in (None, "missing.first", "split.", "split.first.x", "split._attr"):
            self.graph["nodes"]["特征"]["inputs"]["data"] = ref
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "特征.data"):
                validate_graph(self.graph, draft=True)

    def test_cycle_in_another_branch_also_blocks_a_partial_run(self):
        self.graph["nodes"]["split"]["inputs"]["data"] = "特征"
        with self.assertRaisesRegex(ValueError, "循环.*特征.*split"):
            validate_graph(self.graph, target="source")

    def test_missing_reference_identifies_node_and_port_even_after_rename(self):
        node = self.graph["nodes"]["特征"]
        node["name"] = "我的特征"
        node["inputs"] = {"tables": ["source", "missing.output"]}
        with self.assertRaises(GmlError) as caught:
            validate_graph(self.graph)
        report = caught.exception.to_dict()
        self.assertEqual(report["code"], "MISSING_UPSTREAM")
        self.assertEqual(report["nodeId"], "特征")
        self.assertEqual(report["port"], "tables")
        self.assertEqual(report["field"], "nodes.特征.inputs.tables[1]")
        self.assertIn("第 2 条连线", report["message"])
        self.assertIn("missing", report["message"])
        self.assertIn("重新连接", report["message"])

    def test_reference_error_does_not_echo_a_file_path(self):
        self.graph["nodes"]["特征"]["inputs"]["data"] = "D:/私有目录/数据.csv"
        with self.assertRaises(GmlError) as caught:
            validate_graph(self.graph)
        report = caught.exception.to_dict()
        self.assertEqual(report["field"], "nodes.特征.inputs.data")
        self.assertNotIn("私有目录", json.dumps(report, ensure_ascii=False))

    def test_self_reference_is_a_cycle(self):
        self.graph["nodes"]["split"]["inputs"]["data"] = "split.second"
        with self.assertRaisesRegex(ValueError, "循环.*split → split") as caught:
            validate_graph(self.graph)
        self.assertIsInstance(caught.exception.__cause__, CycleError)
        self.assertEqual(
            caught.exception.to_dict()["details"]["cycle"], ["split", "split"]
        )
