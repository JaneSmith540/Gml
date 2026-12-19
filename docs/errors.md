# 友好报错

假设工作流要把「编号」列按文本读取，但 CSV 里只有「金额」列。运行到下游的「取前几行」时，GML 会指出实际出错的数据源。

```text
拼图「source」表格中找不到列「编号」。请对照表头修改列名。
```

## 在 Python 中读取错误

在项目根目录安装基础依赖后，运行下面的示例。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from package.runtime.engine import run
from package.shared._error import GmlError

graph = {
    "schemaVersion": 1,
    "nodes": {
        "source": {
            "type": "dataset.File@1",
            "params": {"file": "样本.csv", "text_columns": "编号"},
        },
        "sample": {"type": "table.FirstRows@1", "inputs": {"data": "source"}},
    },
}
with TemporaryDirectory() as folder:
    (Path(folder) / "样本.csv").write_text("金额\n12\n", encoding="utf-8")
    try:
        run(graph, directory=folder, target="sample")
    except GmlError as error:
        print(error)
        print(error.to_dict())
```

将 `text_columns` 改成 `金额` 或留空即可运行。已有的 `except ValueError` 仍能捕获这些错误，执行拼图时也可以单独捕获 `NodeError`。

## 定位问题

程序按 `code` 区分问题，用户直接阅读 `message`。上例的 `to_dict()` 返回以下内容。

```json
{
  "code": "MISSING_COLUMNS",
  "severity": "error",
  "message": "表格中找不到列「编号」。请对照表头修改列名。",
  "nodeId": "source",
  "field": "text_columns",
  "details": {"missing": ["编号"]}
}
```

`nodeId`、`port`、`field` 和 `details` 只在有对应信息时返回。拼图改名后仍按 ID 定位。输入错误可以精确到端口，例如 `port` 为 `tables`、`field` 为 `nodes.merge.inputs.tables[1]` 时，应检查「合并列」的第 2 条连线。

## 为新拼图写提示

1. 在 [`package/shared/_error/`](../package/shared/_error/) 里按场景写检查。读表相关检查见 [files.py](../package/shared/_error/files.py)，通用参数检查见 [parameters.py](../package/shared/_error/parameters.py)。
2. 在拼图里调用检查函数。报错时说清问题和修改方法。运行引擎会补充拼图 ID。
3. 转换第三方异常时用 `raise ... from exc` 保留原始原因。把排查所需的行数、列名等放进 `details`，不要把底层异常原文或本机目录发给界面。
4. 在拼图旁边加测试，验证错误位置、修改建议和修正后的结果。运行 `python -B -m unittest discover` 时也会[检查报错代码的位置](../tests/test_error_handling.py)。
