"""检查工作流内的组合定义、版本及调用关系。"""

from contextlib import contextmanager
from graphlib import CycleError, TopologicalSorter

from .base import GmlError
from .workflow import as_object, check_name, check_node_id


def versions(library):
    for key, definition in as_object(library, "definitions").items():
        check_node_id(key, field="definitions")
        path = f"definitions.{key}"
        as_object(definition, path, {"name", "versions"})
        check_name(definition.get("name"), f"{path}.name")
        snapshots = definition.get("versions")
        if not isinstance(snapshots, list) or not snapshots:
            raise GmlError(
                "INVALID_DEFINITION_VERSIONS",
                f"{path}.versions 需要至少一个版本，请按发布顺序填写数组。",
                field=f"{path}.versions",
            )
        for number, snapshot in enumerate(snapshots, 1):
            yield key, number, snapshot


@contextmanager
def at_version(key, number):
    # 快照内的 ID 可与画布上的拼图重名，定位到版本，避免误选当前拼图。
    try:
        yield
    except GmlError as exc:
        path = f"definitions.{key}.versions[{number - 1}]"
        if exc.field and exc.field != "工作流":
            path += "." + exc.field
        raise GmlError(
            exc.code,
            f"组合定义「{key}」第 {number} 版有误。{exc.message}",
            field=path,
            details=exc.details,
        ) from exc


def check_root(snapshot, subtrees):
    groups = snapshot.get("groups", {})
    # 组合层级已排除重复成员和循环，只有根组合可以包含全部拼图。
    count = len(snapshot["nodes"]) + len(groups)
    for key, group in groups.items():
        if len(subtrees[key]) == count and "call" not in group:
            return key
    raise GmlError(
        "INVALID_DEFINITION_ROOT",
        "请将所有拼图放入同一个根组合，并移除根组合上的调用信息。",
        field="groups",
    )


def _check_call(key, call, groups, subtree, versions):
    path = f"groups.{key}.call"
    as_object(call, path, {"definition", "version", "bindings"})
    definition, version = call.get("definition"), call.get("version")
    if not isinstance(definition, str) or (definition, 1) not in versions:
        raise GmlError(
            "UNKNOWN_DEFINITION",
            f"{path}.definition 需要填写已有组合定义的 ID。",
            field=f"{path}.definition",
        )
    if type(version) is not int or (definition, version) not in versions:
        raise GmlError(
            "UNKNOWN_DEFINITION_VERSION",
            f"{path}.version 需要填写「{definition}」已有的版本号，请从 1 开始填写。",
            field=f"{path}.version",
        )
    root, source_groups, source_trees = versions[definition, version]
    bindings = as_object(call.get("bindings"), f"{path}.bindings")
    if bindings.get(root) != key:
        raise GmlError(
            "INVALID_CALL_ROOT",
            f"{path}.bindings 需要将定义的根组合「{root}」对应到「{key}」。",
            field=f"{path}.bindings",
        )
    # 调用中可以增删拼图。保留下来的对应关系必须在各自的组合内一一匹配。
    used = set()
    for source, target in bindings.items():
        if (
            source not in source_trees[root]
            or not isinstance(target, str)
            or target not in subtree
            or (source in source_groups) != (target in groups)
            or target in used
        ):
            raise GmlError(
                "INVALID_CALL_BINDING",
                f"{path}.bindings.{source} 无效。请将定义中的拼图逐一对应到调用内"
                "的拼图，组合只能对应组合。",
                field=f"{path}.bindings.{source}",
            )
        used.add(target)
    return definition


def check_calls(groups, subtrees, versions):
    calls = {
        key: _check_call(key, group["call"], groups, subtrees[key], versions)
        for key, group in groups.items()
        if "call" in group
    }
    for key, definition in calls.items():
        for child in subtrees[key]:
            if child != key and calls.get(child) == definition:
                raise GmlError(
                    "RECURSIVE_CALL",
                    f"组合「{key}」已经调用「{definition}」，请移除内部的重复调用「{child}」。",
                    field=f"groups.{child}.call",
                )
    return set(calls.values())


def check_cycles(dependencies):
    try:
        TopologicalSorter(dependencies).prepare()
    except CycleError as exc:
        cycle = exc.args[1]
        raise GmlError(
            "DEFINITION_CYCLE",
            "组合定义形成循环，请检查 " + " → ".join(cycle) + " 的调用关系。",
            field=f"definitions.{cycle[0]}",
            details={"cycle": cycle},
        ) from exc
