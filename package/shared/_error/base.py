"""对外提供可直接显示的中文提示和可供界面定位的字段。"""


class GmlError(ValueError):
    """原始异常保留在 __cause__，不放进给界面的字典。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        node_id: str | None = None,
        port: str | None = None,
        field: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.node_id = node_id
        self.port = port
        self.field = field
        self.details = details or {}

    def to_dict(self) -> dict:
        result = {"code": self.code, "severity": "error", "message": self.message}
        if self.node_id is not None:
            result["nodeId"] = self.node_id
        if self.port is not None:
            result["port"] = self.port
        if self.field is not None:
            result["field"] = self.field
        if self.details:
            result["details"] = self.details
        return result


class NodeError(GmlError):
    """保留已有的 NodeError(node_id, message) 调用方式。"""

    def __init__(self, node_id: str, message: str, *, code="NODE_ERROR", **location):
        super().__init__(code, message, node_id=node_id, **location)

    def __str__(self):
        return f"拼图「{self.node_id}」{self.message}"
