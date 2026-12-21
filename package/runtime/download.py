"""内核在本次下载的临时目录写出整表，进程之间只传递文件名。"""

from uuid import uuid4

import polars as pl

from package.nodes.export.execute import export_table


def write_download(frame: pl.DataFrame, directory) -> dict[str, str]:
    name = f"{uuid4().hex}.csv"
    export_table(frame, filename=name, output_directory=directory)
    return {"file": name}
