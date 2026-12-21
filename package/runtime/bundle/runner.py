"""解压运行包后，用 python run.py 运行全部分支。"""

import argparse
from pathlib import Path
import re

from package.nodes.custom import load_pieces, use_pieces
from package.runtime.engine import WorkflowSession
from package.runtime.preview import preview_result
from package.shared._error import bundle
from package.shared._error.files import check_table_name
from package.shared.protocol.workflow import decode, validate_graph

ROOT = Path(__file__).resolve().parent


def _match_files(nodes, directory):
    # 原名只对应一份上传文件时，允许用户直接放入原始文件。
    names = {}
    files = []
    for node in nodes.values():
        if node["type"] == "dataset.File@1":
            params = node.get("params", {})
            name = params.get("file", "")
            check_table_name(name)
            original = re.sub(r"^[0-9a-f]{12}-", "", name)
            names.setdefault(Path(original), set()).add(name)
            files.append((params, name, original))
    for params, name, original in files:
        if name == original or (directory / name).exists():
            continue
        check_table_name(original)
        if len(names[Path(original)]) > 1:
            bundle.ambiguous_file(original, names[Path(original)])
        params["file"] = original


def _show(key, value, kind):
    info = preview_result(value, limit=1, custom=kind.startswith("custom."))
    print(f"{key}  {info['summary']}")
    for item in info["stats"]:
        print(f"  {item['label']}  {item['value']}")


def main():
    parser = argparse.ArgumentParser(description="运行工作流中的全部拼图")
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data", help="输入表格目录"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output", help="CSV 输出目录"
    )
    args = parser.parse_args()
    graph = decode((ROOT / "workflow.gml.json").read_bytes())
    validate_graph(graph)
    nodes = graph["nodes"]
    _match_files(nodes, args.data_dir)
    if any(node["type"] == "table.Export@1" for node in nodes.values()):
        with bundle.output_directory():
            args.output_dir.mkdir(exist_ok=True, parents=True)
        print(f"CSV 输出目录  {args.output_dir}")
    pieces = ROOT / "pieces"
    session = WorkflowSession(directory=args.data_dir, output_directory=args.output_dir)
    with use_pieces(load_pieces(pieces if pieces.is_dir() else None)):
        for key, value in session.run_all(graph).items():
            _show(key, value, nodes[key]["type"])


if __name__ == "__main__":
    with bundle.running():
        main()
