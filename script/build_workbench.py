"""从 Git 中登记的运行代码和 Vite 构建清单生成工作台压缩包。"""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
WEB = Path("package/frontend/dist")
DEST = ROOT / "dist/gml-workbench.zip"


def runtime_files():
    files = subprocess.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--",
            "package/__init__.py",
            "package/nodes",
            "package/runtime",
            "package/shared",
        ],
        cwd=ROOT,
    )
    for entry in files.decode("utf-8").split("\0"):
        path = Path(entry)
        if path.suffix == ".py" and not path.name.startswith("test_"):
            yield path


def web_files():
    # 包含按需加载的入口。构建目录中与清单无关的文件不进入压缩包。
    manifest = json.loads((ROOT / WEB / ".vite/manifest.json").read_text("utf-8"))
    if not manifest.get("index.html", {}).get("isEntry"):
        raise ValueError("请使用 --manifest 重新构建画布。")
    assets = set()
    for entry in manifest.values():
        for name in [entry["file"], *entry.get("css", []), *entry.get("assets", [])]:
            path = Path(name)
            if path.parent != Path("assets") or path.suffix not in (
                ".js",
                ".css",
                ".svg",
            ):
                raise ValueError(
                    f"画布资源路径不受支持，请检查构建清单中的「{name}」。"
                )
            assets.add(WEB / path)
    yield WEB / "index.html"
    yield WEB / "mark.svg"
    yield from sorted(assets)


def main():
    # 运行包导出功能会读取项目依赖、说明和许可证。
    entries = {
        Path("examples/store-sales.csv"): "examples/store-sales.csv",
        Path("LICENSE"): "LICENSE",
        Path("pyproject.toml"): "pyproject.toml",
        Path("docs/bundle.md"): "docs/bundle.md",
        Path("docs/workbench.md"): "README.md",
    }
    for name in (
        "iris-classifier",
        "quantile-regression",
        "multilabel-classification",
        "multioutput-regression",
        "time-series-forecasting",
    ):
        path = Path(f"examples/{name}.gml.json")
        entries[path] = path.as_posix()
    launcher = Path("script/start.bat")
    if (ROOT / launcher).is_file():
        entries[launcher] = launcher.as_posix()
    for path in (*runtime_files(), *web_files()):
        entries[path] = path.as_posix()

    DEST.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        output = Path(tmp) / DEST.name
        with ZipFile(output, "x", ZIP_DEFLATED) as archive:
            for relative, arcname in entries.items():
                path = ROOT / relative
                if not path.is_file() or path.resolve() != path:
                    raise ValueError(f"缺少文件或文件指向链接，请检查「{relative}」。")
                archive.write(path, arcname)
        output.replace(DEST)
    print(f"工作台已生成，文件为 {DEST.name}。")


if __name__ == "__main__":
    main()
