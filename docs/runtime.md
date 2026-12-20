# 工作流会话

单次运行可以直接调用 `run`。在同一张画布上反复查看不同拼图时，使用 [WorkflowSession](../package/runtime/engine/session.py) 保留已经计算的结果。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from package.runtime.engine import WorkflowSession

with TemporaryDirectory() as root:
    Path(root, "样本.csv").write_text("分数\n10\n20\n30\n", encoding="utf-8")
    graph = {"schemaVersion": 1, "nodes": {
        "source": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
        "head": {"type": "table.FirstRows@1", "inputs": {"data": "source"}},
    }}
    session = WorkflowSession(directory=root)
    session.run(graph, target="head")
    graph["nodes"]["head"]["params"] = {"count": 2}
    print(session.run(graph, target="head").rows())
    print(session.executed, session.reused)
    session.clear()
```

第二次运行只计算 `head`，复用 `source`。结果包含 10 和 20 两行。

- `executed` 和 `reused` 分别列出本次实际计算和直接复用的拼图 ID。执行器仍会检查目标依赖的连线和参数。
- 改名和移动拼图不影响计算。修改类型、参数或输入引用后，相关拼图和依赖它的下游需要重算。本地文件按文件标识、大小和时间等信息判断是否变化。
- 同一会话会保留生成的数据样本，方便比较不同模型。需要重新采样时调用 `clear()`。每次运行到「导出文件」都执行写入。
- 同一个会话按顺序使用。返回的对象可能供后续拼图复用，请避免原地修改。清空会话会释放它持有的结果，调用方持有的引用仍然有效。

## 按页查看结果

[preview_result](../package/runtime/preview.py) 接收一块拼图或一个出口的实际结果。返回值包含摘要 `summary`、指标 `stats` 和表格列表 `tables`。每张表都有列名、列类型、空值数、总行数和当前页的样本。

```python
import polars as pl
from package.runtime.preview import preview_result

table = pl.DataFrame({"编号": ["007", "008", "009"]})
page = preview_result(table, offset=1, limit=1)
print(page["tables"][0]["rows"])
```

`offset` 从 0 开始，`limit` 可设为 1 到 100。上例只返回编号 008，表格本身仍有三行。划分结果的两张切片可以分别查看。查看训练模型时只展示模型摘要和特征名，需要逐行预测时选择 `predictions` 出口。

## 常驻 Python 进程

[LocalKernel](../package/runtime/kernel.py) 在首次计算时启动独立的 Python 进程。服务与内核通过进程间管道传递 JSON，模型、特征矩阵和完整表格留在内核中。内核只接受工作流请求，没有执行任意 Python 源码的接口。

| 请求 | 参数 | 行为 |
|---|---|---|
| `run` | `workspace`、`graph`、`target` | 运行到指定拼图或出口，返回 `runId`、执行记录和第一页预览 |
| `page` | `workspace`、`runId`、`offset` | 按运行编号读取最近一次结果，每页最多 25 行 |
| `reset` | 空对象 | 停止进程，释放所有起点的结果。下次运行时启动进程 |

三个起点 `sklearn`、`local`、`empty` 各有独立会话。同一起点完成下一次运行后，上一次的运行编号失效。翻页不会重复执行工作流。

内核一次处理一个请求。默认计算时限为 300 秒，可在创建内核时设置 `timeout`。超时会停止进程并释放所有会话。通过 Python 直接创建内核时，请在脚本的 `if __name__ == "__main__"` 中使用 `with LocalKernel() as kernel`，离开代码块时自动关闭进程。
