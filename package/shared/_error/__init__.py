"""把拼图的错误关联到工作流中可定位的实例。"""


class NodeError(ValueError):
    def __init__(self, node_id: str, message: str):
        self.node_id = node_id
        super().__init__(f"拼图「{node_id}」{message}")
