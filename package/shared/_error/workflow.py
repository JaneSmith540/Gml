"""校验工作流字段和引用，保留拼图 ID、端口和 JSON 字段的位置。"""

import re
from contextlib import contextmanager
from graphlib import CycleError, TopologicalSorter

from .base import GmlError
from .node import require_target

_NODE_ID = re.compile(r"[\w-]{1,64}")


def check_fields(value, path, allowed, *, node_id=None):
    extra = value.keys() - allowed
    if extra:
        names = sorted(extra)
        raise GmlError(
            "UNKNOWN_FIELDS",
            f"{path} 有未知字段「{'、'.join(names)}」，请核对字段名。",
            field=path,
            node_id=node_id,
            details={"fields": names},
        )


def as_object(value, path, allowed=None, *, node_id=None):
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise GmlError(
            "EXPECTED_OBJECT",
            f"{path} 必须是对象，请用花括号包住各个字段。",
            field=path,
            node_id=node_id,
        )
    if allowed is not None:
        check_fields(value, path, allowed, node_id=node_id)
    return value


def check_comments(owner, *, node_id=None):
    if "comments" not in owner:
        return
    path = f"nodes.{node_id}.comments" if node_id else "comments"
    keys = {"before", "inline"} if node_id else {"before", "inline", "after"}
    comments = as_object(owner["comments"], path, keys, node_id=node_id)
    for key, value in comments.items():
        field = f"{path}.{key}"
        lines = [value] if key == "inline" else value
        if not isinstance(lines, list) or any(
            not isinstance(line, str) or not re.fullmatch(r"#[^\r\n\0]*", line)
            for line in lines
        ):
            raise GmlError(
                "INVALID_COMMENT",
                f"{field} 的每条注释须以 # 开头且只占一行，inline 使用文本，其余使用列表。",
                field=field,
                node_id=node_id,
            )
        # Python 可能按文件前两行的编码声明重新解码整个脚本。
        if not node_id and key == "before":
            for line in lines[:2]:
                match = re.search(r"coding[:=][ \t]*([-_.a-zA-Z0-9]+)", line)
                if match and match[1].lower().replace("_", "-") not in {
                    "utf8",
                    "utf-8",
                    "utf-8-sig",
                }:
                    raise GmlError(
                        "INVALID_COMMENT", "请使用 UTF-8 编码声明。", field=field
                    )


def as_number(value, path, low, high, *, node_id=None):
    if type(value) not in (int, float) or not low <= value <= high:
        raise GmlError(
            "NUMBER_OUT_OF_RANGE",
            f"{path} 需要 {low} 到 {high} 之间的有限数字。",
            field=path,
            node_id=node_id,
        )
    return float(value)


def check_version(version):
    if type(version) is not int or version != 1:
        raise GmlError(
            "WORKFLOW_VERSION",
            "工作流需要整数 schemaVersion=1，请检查文件版本。",
            field="schemaVersion",
        )


def check_nodes(nodes, *, draft, target):
    if len(nodes) > 256:
        raise GmlError(
            "TOO_MANY_NODES",
            "nodes 最多包含 256 块拼图，请将工作流拆开运行。",
            field="nodes",
            details={"count": len(nodes), "limit": 256},
        )
    if not nodes and not draft:
        raise GmlError(
            "EMPTY_WORKFLOW", "工作流为空，请添加拼图后再运行。", field="nodes"
        )
    if target is None:
        return
    require_target(target)
    if target not in nodes:
        raise GmlError(
            "UNKNOWN_TARGET",
            "target 必须是已有拼图的 ID，请重新选择运行终点。",
            field="target",
        )


def check_node_id(key, *, field="nodes"):
    if key in {"__proto__", "constructor", "prototype"}:
        raise GmlError(
            "RESERVED_NODE_ID",
            f"拼图 ID {key!r} 是保留名称，请换一个 ID。",
            field=field,
        )
    if not _NODE_ID.fullmatch(key):
        raise GmlError(
            "INVALID_NODE_ID",
            "请将拼图 ID 改为 1 到 64 个字母、汉字、数字、下划线或短横线。",
            field=field,
        )


def check_name(name, path, *, node_id=None):
    if (
        not isinstance(name, str)
        or not name.strip()
        or len(name) > 40
        or not name.isprintable()
    ):
        raise GmlError(
            "INVALID_NODE_NAME",
            f"{path} 需要 1 到 40 个可显示字符，不能全是空格。",
            field=path,
            node_id=node_id,
        )


def check_position(point, path, *, node_id=None):
    for axis in ("x", "y"):
        as_number(
            point.get(axis), f"{path}.{axis}", -1_000_000, 1_000_000, node_id=node_id
        )


def _check_interface(interface, path, members):
    as_object(interface, path, {"inputs", "outputs", "params"})
    for section, entries in interface.items():
        as_object(entries, f"{path}.{section}")
        for ref, label in entries.items():
            field = f"{path}.{section}.{ref}"
            owner, _, port = ref.partition(".")
            name, colon, index = port.partition(":")
            if not name.isidentifier() or name.startswith("_"):
                raise GmlError(
                    "INVALID_GROUP_REFERENCE",
                    f"{field} 需要填写拼图 ID 和字段名，例如 fit.algorithm。",
                    field=field,
                )
            if colon and (
                section != "inputs"
                or not re.fullmatch(r"0|[1-9][0-9]{0,15}", index)
                or int(index) > 2**53 - 1
            ):
                raise GmlError(
                    "INVALID_GROUP_INDEX",
                    f"{field} 只有多输入端口可加序号，请从 0 开始填写，例如 merge.tables:0。",
                    field=field,
                )
            if owner not in members:
                raise GmlError(
                    "UNKNOWN_GROUP_REFERENCE",
                    f"{field} 只能引用组合内部的普通拼图，请检查拼图 ID。",
                    field=field,
                )
            if label is not None or section == "params":
                check_name(label, field)


def invalid_model_output(key, group):
    raise GmlError(
        "INVALID_MODEL_OUTPUT",
        f"组合「{group['name']}」的自定义模型出口必须来自组内已公开的训练模型。"
        "请逐层公开模型出口，或取消指定。",
        field=f"groups.{key}.modelOutput",
        node_id=key,
    )


def check_groups(groups, nodes):
    """检查组合层级和接口引用，不加载拼图声明或改变实际的连线。"""
    as_object(groups, "groups")
    if len(groups) > 256:
        raise GmlError(
            "TOO_MANY_GROUPS", "工作流最多包含 256 个组合拼图。", field="groups"
        )

    assigned = set()
    nesting = TopologicalSorter()
    for key, group in groups.items():
        check_node_id(key, field="groups")
        path = f"groups.{key}"
        if key in nodes:
            raise GmlError(
                "DUPLICATE_GROUP_ID",
                f"组合拼图「{key}」与已有拼图使用相同的 ID，请换一个 ID。",
                field=path,
                node_id=key,
            )
        as_object(
            group,
            path,
            {"name", "x", "y", "members", "interface", "call", "modelOutput"},
        )
        check_name(group.get("name"), f"{path}.name")
        check_position(group, path)
        members = group.get("members")
        if not isinstance(members, list):
            raise GmlError(
                "INVALID_GROUP_MEMBERS",
                f"{path}.members 需要填写拼图 ID 数组。空组合请填写 []。",
                field=f"{path}.members",
            )
        for index, member in enumerate(members):
            field = f"{path}.members[{index}]"
            if not isinstance(member, str) or (
                member not in nodes and member not in groups
            ):
                raise GmlError(
                    "UNKNOWN_GROUP_MEMBER",
                    f"{field} 需要填写已有拼图或组合拼图的 ID。",
                    field=field,
                )
            if member in assigned:
                raise GmlError(
                    "DUPLICATE_GROUP_MEMBER",
                    f"「{member}」只能属于一个直接上级，请移除 {field} 的重复引用。",
                    field=field,
                )
            assigned.add(member)
        nesting.add(key, *members)
    try:
        order = list(nesting.static_order())
    except CycleError as exc:
        cycle = exc.args[1]
        raise GmlError(
            "GROUP_CYCLE",
            "组合拼图嵌套形成循环，请检查 " + " → ".join(cycle) + " 的成员。",
            field=f"groups.{cycle[0]}.members",
            details={"cycle": cycle},
        ) from exc

    # 先处理子组合。外层可用原拼图 ID 引用后代，不能引用相邻分支。
    descendants = {key: {key} for key in nodes}
    for key in order:
        if key not in groups:
            continue
        group = groups[key]
        descendants[key] = set().union(*(descendants[k] for k in group["members"]))
        if "interface" in group:
            _check_interface(
                group["interface"],
                f"groups.{key}.interface",
                descendants[key] & nodes.keys(),
            )
        # 公开项只指向普通拼图。调用与定义的对应关系还需要包括嵌套组合及其自身。
        descendants[key].add(key)
    return descendants


def check_node_fields(key, node):
    if "name" in node:
        check_name(node["name"], f"nodes.{key}.name", node_id=key)
    if not isinstance(node.get("type"), str) or not node["type"].strip():
        raise GmlError(
            "MISSING_NODE_TYPE",
            f"{key}.type 需要填写拼图类型。",
            field=f"nodes.{key}.type",
            node_id=key,
        )
    if "inputCount" in node:
        count = node["inputCount"]
        if type(count) is not int or count < 0:
            raise GmlError(
                "INVALID_INPUT_COUNT",
                f"{key}.inputCount 需要非负整数。",
                field=f"nodes.{key}.inputCount",
                node_id=key,
            )


def upstream(ref, nodes, key, port, index=None):
    """校验单条连线。多输入端口保留出错连线在数组中的下标。"""
    suffix = f"[{index}]" if index is not None else ""
    path = f"{key}.{port}{suffix}"
    if index is not None:
        path += f"（第 {index + 1} 条连线）"
    location = {
        "node_id": key,
        "port": port,
        "field": f"nodes.{key}.inputs.{port}{suffix}",
    }
    if not isinstance(ref, str):
        raise GmlError(
            "INVALID_INPUT_REFERENCE",
            f"输入 {path} 需要连接到已有拼图，请填写拼图 ID。",
            **location,
        )
    parent, dot, output = ref.partition(".")
    if not _NODE_ID.fullmatch(parent):
        raise GmlError(
            "INVALID_INPUT_REFERENCE",
            f"输入 {path} 的拼图 ID 无效，请重新连接上游拼图。",
            **location,
        )
    if parent not in nodes:
        raise GmlError(
            "MISSING_UPSTREAM",
            f"输入 {path} 引用的拼图「{parent}」不存在，请重新连接上游拼图。",
            **location,
        )
    if dot and (not output.isidentifier() or output.startswith("_")):
        raise GmlError(
            "INVALID_OUTPUT_REFERENCE",
            f"输入 {path} 需要拼图 ID 或 ID.输出名，请检查输出名。",
            **location,
        )
    return parent


@contextmanager
def checking_cycles():
    try:
        yield
    except CycleError as exc:
        cycle = exc.args[1]
        raise GmlError(
            "WORKFLOW_CYCLE",
            "拼图连线形成循环，请检查 " + " → ".join(cycle) + "，断开其中一条连线。",
            node_id=cycle[0],
            details={"cycle": cycle},
        ) from exc
