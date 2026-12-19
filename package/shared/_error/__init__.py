"""GML 友好报错。工作流协议只依赖标准库，按需导入各类检查。"""

from .base import GmlError, NodeError

__all__ = ["GmlError", "NodeError"]
