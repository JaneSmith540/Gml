"""在本机启动 GML 画布和 Python 内核。"""

from argparse import ArgumentParser
import webbrowser

from package.shared._error.http import launching

from .server import create_server


def main():
    parser = ArgumentParser(description="启动 GML 本机工作台")
    parser.add_argument("--open", action="store_true", help="启动后打开浏览器")
    parser.add_argument(
        "--port", type=int, default=8769, help="本机端口，0 表示自动选择"
    )
    parser.add_argument(
        "--project-dir",
        dest="project_directory",
        help="在已有项目文件夹内保存画布、上传文件和对象版本",
    )
    parser.add_argument(
        "--data-dir", dest="directory", help="读取已有目录中的文件，停用上传"
    )
    parser.add_argument(
        "--pieces-dir",
        dest="pieces_directory",
        help="从指定目录加载受信任的自定义 Python 拼图",
    )
    parser.add_argument(
        "--output-dir", dest="output_directory", help="保存工件和「导出文件」使用的目录"
    )
    parser.add_argument(
        "--timeout", type=int, default=300, help="内核计算时限，单位为秒"
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("计算时限必须大于 0 秒。")
    open_browser = vars(args).pop("open")
    with launching(parser), create_server(**vars(args)) as server:
        if server.project:
            print(
                f"项目「{server.project.name}」的画布、上传文件和对象版本会保留在项目的 .gml 目录。"
            )
        print(
            f"GML 已启动，请打开 http://{server.address}/ ，按 Ctrl+C 停止。",
            flush=True,
        )
        if open_browser and not webbrowser.open(f"http://{server.address}/"):
            print("请复制上方地址到浏览器。", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
