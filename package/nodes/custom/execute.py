"""只在运行目标依赖的拼图时执行本机已授权的代码。"""

from dataclasses import dataclass
import sys
from types import ModuleType, SimpleNamespace
from uuid import uuid4

from package.shared._error.custom import check_outputs, executing
from .definition import check_values


class Outputs(SimpleNamespace):
    """把命名出口同时提供给工作流和 Python 脚本。"""


@dataclass(frozen=True)
class Piece:
    kind: str
    spec: dict
    requirements: tuple[str, ...]
    source: str

    def execute(self, /, **kwargs):
        fields = self.spec["params"]
        values = {
            name: kwargs.get(name, field["default"]) for name, field in fields.items()
        }
        check_values(values, fields)
        with executing(self.kind):
            # dataclass 等装饰器需要通过模块名解析延迟注解。运行结束后释放临时模块。
            name = f"gml_piece_{uuid4().hex}"
            module = ModuleType(name)
            sys.modules[name] = module
            try:
                exec(compile(self.source, self.kind, "exec"), vars(module))
                value = module.execute(**{**values, **kwargs})
            finally:
                sys.modules.pop(name, None)
            if "outputs" not in self.spec:
                return value
            check_outputs(self.kind, value, self.spec["outputs"])
            return Outputs(**value)
