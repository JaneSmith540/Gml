"""检查业务代码里的显式报错位置，不导入拼图，也不限制模块互相调用。"""

import ast
import builtins
from pathlib import Path
import unittest

PACKAGE = Path(__file__).resolve().parents[1] / "package"
ERRORS = PACKAGE / "shared" / "_error"


def error_sites(source):
    tree = ast.parse(source)
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = node.module if isinstance(node, ast.ImportFrom) else None
            for item in node.names:
                name = f"{module}.{item.name}" if module else item.name
                aliases[item.asname or item.name] = name

    for node in ast.walk(tree):
        if isinstance(node, (ast.Raise, ast.ExceptHandler, ast.Assert)):
            yield node.lineno, type(node).__name__
        elif isinstance(node, ast.Call) and isinstance(
            node.func, (ast.Name, ast.Attribute)
        ):
            root, dot, tail = ast.unparse(node.func).partition(".")
            name = aliases.get(root, root) + dot + tail
            cls = getattr(builtins, name.removeprefix("builtins."), None)
            if (
                (isinstance(cls, type) and issubclass(cls, BaseException))
                or name.rsplit(".", 1)[-1] in {"GmlError", "NodeError"}
                or name
                in {"warnings.warn", "warnings.warn_explicit", "contextlib.suppress"}
            ):
                yield node.lineno, name


class ErrorHandlingTests(unittest.TestCase):
    def test_report_errors_in_shared_directory(self):
        problems = []
        for path in sorted(PACKAGE.rglob("*.py")):
            if ERRORS in path.parents or path.name.startswith("test_"):
                continue
            for line, kind in error_sites(path.read_text(encoding="utf-8")):
                problems.append(f"{path.relative_to(PACKAGE.parent)}:{line} {kind}")
        self.assertFalse(
            problems, "请将报错处理放到 package/shared/_error/\n" + "\n".join(problems)
        )

    def test_detects_direct_errors_and_allows_normal_calls(self):
        source = """from warnings import warn as hint
from .other import read
try:
    read()
except OSError:
    hint("注意")
    raise
"""
        self.assertEqual(
            sorted(error_sites(source)),
            [(5, "ExceptHandler"), (6, "warnings.warn"), (7, "Raise")],
        )
        self.assertEqual(
            list(error_sites("try:\n    read()\nfinally:\n    close()")), []
        )
