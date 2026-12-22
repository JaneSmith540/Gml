"""检查注释的归属、往返和执行边界。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from package.runtime.engine import WorkflowSession
from package.runtime.python_view import generate_python, parse_python
from package.shared._error import GmlError

HEADER = "from package.runtime import steps as ml"


class CommentTests(unittest.TestCase):
    def test_attachment_and_round_trip(self):
        source = f"""# 读表
{HEADER}  # 工作流
# 样本
raw = ml.read_table(
    # 文件名含井号
    file="a#b.csv",  # 本机文件
)  # 原表
# 检查
head = ml.first_rows(raw, count=2)  # 行数
# 完成
"""
        graph = parse_python("\ufeff" + source.replace("\n", "\r\n"))
        self.assertEqual(
            graph["comments"],
            {"before": ["# 读表"], "inline": "# 工作流", "after": ["# 完成"]},
        )
        self.assertEqual(
            graph["nodes"]["raw"]["comments"],
            {"before": ["# 样本", "# 文件名含井号", "# 本机文件"], "inline": "# 原表"},
        )
        graph["nodes"]["head"]["params"]["count"] = 5
        text = generate_python(graph)
        self.assertIn("# 检查\nhead = ml.first_rows(data=raw, count=5)  # 行数", text)
        self.assertEqual(parse_python(text), graph)
        del graph["nodes"]["head"]
        self.assertTrue(generate_python(graph).endswith("  # 原表\n# 完成\n"))

    def test_comments_can_be_removed_without_affecting_cache(self):
        source = HEADER + "\nraw = ml.read_table(file='a.csv')"
        graph = parse_python("# 说明\n" + source + "  # 原表")
        clean = parse_python(source, base=graph)
        self.assertNotIn("comments", clean)
        self.assertNotIn("comments", clean["nodes"]["raw"])
        with TemporaryDirectory() as folder:
            Path(folder, "a.csv").write_text("x\n1\n", encoding="utf-8")
            session = WorkflowSession(directory=folder)
            session.run(graph, target="raw")
            session.run(clean, target="raw")
            self.assertEqual(session.reused, ["raw"])

    def test_reject_unsafe_or_malformed_comments(self):
        graph = parse_python(HEADER + "\nraw = ml.read_table()")
        for value in ["print(1)", "#\nprint(1)", "#\rprint(1)", "#\0", ["#"]]:
            graph["nodes"]["raw"]["comments"] = {"inline": value}
            with self.subTest(value=value), self.assertRaises(GmlError) as caught:
                generate_python(graph)
            self.assertEqual(caught.exception.node_id, "raw")
        with self.assertRaisesRegex(GmlError, "UTF-8"):
            parse_python("#!/usr/bin/python\n# coding: utf-7\n" + HEADER)
