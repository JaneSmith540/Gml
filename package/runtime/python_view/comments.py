"""用语句位置关联 Python 注释，避免将字符串里的井号识别为注释。"""

from io import StringIO
from tokenize import COMMENT, generate_tokens


def attach_comments(source, body, graph):
    owners = [graph, *graph["nodes"].values()]
    index = 0
    reader = StringIO(source.removeprefix("\ufeff"), newline=None)
    for token in generate_tokens(reader.readline):
        if token.type != COMMENT:
            continue
        line = token.start[0]
        while index + 1 < len(body) and body[index + 1].lineno <= line:
            index += 1
        end = body[index].end_lineno
        if line == end:
            owners[index].setdefault("comments", {})["inline"] = token.string
            continue
        # 调用会折叠为一行，实参之间的注释按原顺序放到对应拼图前。
        target = index if line < end else index + 1
        if target == len(owners):
            graph.setdefault("comments", {}).setdefault("after", []).append(
                token.string
            )
        else:
            notes = owners[target].setdefault("comments", {})
            notes.setdefault("before", []).append(token.string)


def with_comments(text, owner):
    notes = owner.get("comments", {})
    if "inline" in notes:
        text += "  " + notes["inline"]
    return [*notes.get("before", []), text]
