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
