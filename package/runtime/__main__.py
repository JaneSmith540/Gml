"""在本机启动 GML 画布和 Python 内核。"""

from argparse import ArgumentParser
import webbrowser

from package.shared._error.http import allow_port_fallback, launching

from .server import create_server


def _start_server(port, open_browser, **settings):
    with allow_port_fallback(open_browser and port is None):
        return create_server(port=8769 if port is None else port, **settings)
    print("端口 8769 已被占用，将使用其他端口。要查看原来的草稿，请回到原地址。")
    return create_server(port=0, **settings)


def main():
    parser = ArgumentParser(description="启动 GML 本机工作台")
    parser.add_argument("--port", type=int, help="本机端口，默认 8769，0 表示自动选择")
    parser.add_argument(
        "--open", dest="open_browser", action="store_true", help="自动打开工作流画布"
    )
    parser.add_argument(
        "--data-dir", dest="directory", help="读取已有目录中的文件，停用临时上传"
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
    with launching(parser), _start_server(**vars(args)) as server:
        url = f"http://{server.address}/"
        print(f"GML 已启动，请打开 {url} ，按 Ctrl+C 停止。", flush=True)
        if args.open_browser and not webbrowser.open(url):
            print("无法自动打开浏览器，请复制上方地址到浏览器。", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
