![GML 木纹拼图与横版标志](docs/brand/gml-banner.png)

# GML · Graphical Machine Learning

**面向机器学习的可视化编程环境**

GML 用拼图表示读取数据、处理特征、训练和预测等步骤。连线表示数据从哪块拼图流到哪块拼图。工作流保存为 JSON，方便查看和修改。

当前仓库先提供工作流的读取、结构检查和依赖排序。画布、内核和模型训练将在后续 PR 中逐步加入。

## 检查一条工作流

在项目根目录运行 `python`，将下面的代码粘贴到 Python 3.11 解释器。检查工作流只用到标准库。

```python
from package.shared.protocol.workflow import check_graph_size, decode, validate_graph

graph = decode("""
{
  "schemaVersion": 1,
  "nodes": {
    "merge": {"type": "table.Merge@1", "inputs": {"tables": ["tree.predictions", "forest.predictions"]}},
    "tree": {"type": "table.Fit@1", "inputs": {"data": "source"}, "params": {"algorithm": "tree"}},
    "forest": {"type": "table.Fit@1", "inputs": {"data": "source"}, "params": {"algorithm": "forest"}},
    "source": {"type": "dataset.File@1"}
  }
}
""")
check_graph_size(graph)
print(validate_graph(graph))
```

输出为 `['source', 'tree', 'forest', 'merge']`。即使把下游写在最前面，检查器也会先找到数据来源。两个模型共用一份输入，所以 `source` 只出现一次。

把 `forest.predictions` 改成 `missing.predictions`，再运行一次。错误信息会指出 `merge.tables[1]` 引用了不存在的拼图。数组下标从 0 开始，这里指第二条连线。

工作流检查只读取结构和引用，不会加载数据或执行拼图。拼图能否处理这些输入，由后续的执行引擎判断。

## 运行测试

```sh
python -B -m unittest discover -s package -t . -v
```

检查逻辑见[工作流协议](package/shared/protocol/workflow.py)，输入和错误示例见[单元测试](package/shared/protocol/test_workflow.py)。

## 许可证

[Apache License 2.0](LICENSE)
