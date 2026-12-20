"""运行 python -m package.nodes.ports 输出当前环境可用的端口声明。"""

import json

from package.shared.protocol.ports import Ports

from .catalog import specifications


def port_catalog():
    return {key: Ports.from_spec(spec).to_dict() for key, spec in specifications()}


if __name__ == "__main__":
    print(json.dumps(port_catalog(), ensure_ascii=True, indent=2))
