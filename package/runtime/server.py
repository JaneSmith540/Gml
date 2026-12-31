"""用同一个本机地址提供画布和工作流请求。"""

from contextlib import ExitStack
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.parse import unquote
from uuid import uuid4

from package.nodes.custom import load_pieces, use_pieces
from package.nodes.editor import editor_catalog
from package.shared._error import http as checks
from package.shared._error.project import require_project
from package.shared._error.files import check_table_name
from package.shared.protocol.workflow import as_object, decode

from .bundle import build_bundle
from .kernel import LocalKernel
from .column_hints import infer_columns
from .project import Project
from .python_view import generate_python, parse_python


def _assets(root, token, upload, output, pieces, project):
    # 只从构建目录预载页面和前端资源，请求路径不参与文件系统寻址。
    index = root / "index.html"
    checks.check_static(index)
    meta = f'<meta name="gml-token" content="{token}">'
    if pieces:
        catalog = editor_catalog((kind, piece.spec) for kind, piece in pieces.items())
        content = escape(json.dumps(catalog, allow_nan=False), quote=True)
        meta += f'<meta name="gml-pieces" content="{content}">'
    if project:
        meta += (
            f'<meta name="gml-project" content="{escape(project.name, quote=True)}">'
        )
    if upload:
        meta += '<meta name="gml-upload" content="enabled">'
    if output:
        meta += '<meta name="gml-output" content="enabled">'
    html = index.read_text(encoding="utf-8").replace("<head>", "<head>" + meta, 1)
    files = {"/": ("text/html; charset=utf-8", html.encode())}
    types = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
    for path in [root / "mark.svg", *(root / "assets").glob("*")]:
        if path.suffix in types and path.is_file() and not path.is_symlink():
            files["/" + path.relative_to(root).as_posix()] = (
                types[path.suffix],
                path.read_bytes(),
            )
    return files


class _Server(ThreadingHTTPServer):
    kernel = None
    uploads = None
    project = None
    upload_directory = None

    def server_close(self):
        super().server_close()
        try:
            if self.kernel is not None:
                self.kernel.close()
            if self.uploads is not None:
                self.uploads.cleanup()
        finally:
            if self.project is not None:
                self.project.close()


class _Handler(BaseHTTPRequestHandler):
    timeout = 30

    def _send(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status, value):
        self._send(
            status, "application/json", json.dumps(value, allow_nan=False).encode()
        )

    def do_GET(self):
        with checks.responding(self._json):
            checks.check_access(self.headers, self.server.address)
            asset = self.server.assets.get(self.path.partition("?")[0])
            if asset is None:
                self.send_error(404)
                return
            self._send(200, *asset)

    def do_POST(self):
        with checks.responding(self._json), use_pieces(self.server.pieces):
            checks.check_access(self.headers, self.server.address, self.server.token)
            if self.path == "/api/file":
                self._upload()
                return
            if self.path not in (
                "/api/project/load",
                "/api/project/save",
                "/api/run",
                "/api/run-all",
                "/api/columns",
                "/api/column-hints",
                "/api/page",
                "/api/object-preview",
                "/api/importance",
                "/api/column-stats",
                "/api/profile-object",
                "/api/save",
                "/api/download",
                "/api/bundle",
                "/api/objects",
                "/api/rename-object",
                "/api/reset",
                "/api/python/generate",
                "/api/python/parse",
            ):
                self.send_error(404)
                return
            length = checks.body_length(self.headers, "application/json", 1024**2)
            payload = decode(self.rfile.read(length))
            if self.path == "/api/bundle":
                as_object(payload, "导出运行包", {"graph"})
                self._download("bundle", payload, "application/zip", "gml-workflow.zip")
                return
            if self.path == "/api/download":
                self._download(
                    "download", payload, "text/csv; charset=utf-8", "data.csv"
                )
                return
            if self.path == "/api/save" and self.server.kernel.output_directory is None:
                self._download("save", payload, "application/zip", "artifact.zip")
                return
            # 草稿转换只读拼图声明，独立于内核的运行状态和最近一次结果。
            if self.path == "/api/project/load":
                require_project(self.server.project)
                as_object(payload, "打开项目草稿", {"workspace"})
                response = self.server.project.drafts.load(payload.get("workspace"))
            elif self.path == "/api/project/save":
                require_project(self.server.project)
                as_object(payload, "保存项目草稿", {"workspace", "revision", "graph"})
                response = self.server.project.drafts.save(
                    payload.get("workspace"),
                    payload.get("revision"),
                    payload.get("graph"),
                )
            elif self.path == "/api/python/generate":
                as_object(payload, "生成请求", {"graph"})
                response = {"source": generate_python(payload.get("graph"))}
            elif self.path == "/api/python/parse":
                as_object(payload, "导入请求", {"source", "base"})
                response = {
                    "graph": parse_python(
                        payload.get("source"), base=payload.get("base")
                    )
                }
            else:
                response = self.server.kernel.request(self.path[5:], payload)
            if self.path == "/api/column-hints" and response is None:
                response = infer_columns(
                    payload.get("graph"),
                    payload.get("target"),
                    self.server.kernel.directory,
                )
            self._json(200, response)

    def _download(self, action, payload, content_type, name):
        # 临时目录由服务逐次创建，和页面能提供的请求字段分开传递。
        with TemporaryDirectory(prefix="gml-download-") as directory:
            if action == "bundle":
                result = build_bundle(payload.get("graph"), directory)
            else:
                result = self.server.kernel.request(action, payload, transfer=directory)
            path = Path(directory) / result["file"]
            with path.open("rb") as stream:
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{name}"'
                )
                self.send_header("Content-Length", str(path.stat().st_size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                copyfileobj(stream, self.wfile, length=1024**2)

    def _upload(self):
        length = checks.body_length(
            self.headers, "application/octet-stream", 128 * 1024**2
        )
        checks.check_upload(self.server.upload_directory is not None, length)
        name = unquote(self.headers.get("X-GML-File", ""))
        check_table_name(name)
        root = self.server.upload_directory
        # 为每次选择生成独立文件名，防止同名表格改变其他拼图读取的内容。
        stored = f"{uuid4().hex[:12]}-{name}"
        with TemporaryDirectory(dir=root) as staging:
            path = Path(staging) / "upload"
            with path.open("wb") as stream:
                while length:
                    chunk = self.rfile.read(min(length, 1024**2))
                    checks.check_chunk(chunk)
                    stream.write(chunk)
                    length -= len(chunk)
            path.rename(root / stored)
        self._json(200, {"file": stored})


def create_server(
    *,
    port=0,
    directory=None,
    output_directory=None,
    pieces_directory=None,
    project_directory=None,
    static=None,
    timeout=300,
):
    """一个服务对应一个项目。文件目录只能由启动服务的调用方指定。"""
    root = (
        Path(static)
        if static
        else Path(__file__).resolve().parents[1] / "frontend" / "dist"
    )
    directory = checks.directory(directory, "数据目录")
    output = checks.directory(output_directory, "导出目录")
    if pieces_directory is None:
        pieces_directory = os.environ.get("GML_PIECES_DIR") or None
    pieces = load_pieces(checks.directory(pieces_directory, "自定义拼图目录"))
    token = secrets.token_urlsafe(32)
    folder = checks.directory(project_directory, "项目目录")
    with ExitStack() as startup:
        server = _Server(("127.0.0.1", port), _Handler)
        startup.callback(server.server_close)
        server.token = token
        server.pieces = pieces
        project = server.project = Project(folder) if folder else None
        server.assets = _assets(
            root, token, directory is None, output is not None, pieces, project
        )
        if directory is None:
            if project:
                server.upload_directory = project.uploads
            else:
                server.uploads = TemporaryDirectory(prefix="gml-data-")
                server.upload_directory = Path(server.uploads.name)
        server.kernel = LocalKernel(
            directory=directory or server.upload_directory,
            output_directory=output,
            timeout=timeout,
            pieces=pieces,
            project_objects=project.objects if project else None,
        )
        server.address = f"127.0.0.1:{server.server_port}"
        startup.pop_all()
        return server
