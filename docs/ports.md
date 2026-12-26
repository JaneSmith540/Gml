# 拼图如何声明输入和输出

## 数据按结构分类

原表、切片和预测表都是 `Data("Table")`。例如，合并列只需要知道输入是表格。预测结果也可以选列、合并，再用于下一次训练。

| 格式 | 示例 |
|---|---|
| `Table` | Polars 表格和切片 |
| `ModelDefinition` | 「选择模型」输出的算法选择，可接「配置模型」或「训练模型」 |
| `ConfiguredModel` | 「配置模型」输出的算法和参数，可接「训练模型」 |
| `Matrix` | 二维 NumPy 数组 |
| `SparseMatrix` | 二维 SciPy 稀疏矩阵 |
| `Scalar` | 单个数值或文本 |

```python
from package.shared.protocol.data import Data

print(Data("Table").to_dict())
print(Data.from_object(42).format)
```

声明只描述结构。识别对象时不复制数据，也不会把稀疏矩阵转成稠密矩阵。自定义类型可以使用 `Data.from_object(value, formats={Image: "Image"})` 指定格式。每块拼图仍需明确声明自己能处理哪些格式。

## 模型按能力接线

同一个对象可以提供多种能力。例如，KMeans 可以转换特征，也可以预测簇编号。一个要求 `predict` 的输入允许接入同时提供 `transform` 和 `predict` 的模型。

```python
from package.shared.protocol.model import Model

provided = Model("predict", "transform")
print(Model("predict").accepts(provided))
print(Model("predict_proba").accepts(provided))
```

输出依次是 `True`、`False`。用 `Model.from_object(obj)` 可以检查常用方法，额外的自定义方法可以传入 `extra=("sample",)`。能力只说明对象提供相应方法，实际运行时仍要检查特征列和数据形状。

## 执行时取哪个出口

| 工作流引用 | 返回内容 | 用途 |
|---|---|---|
| `prep.prepared` | 已处理的训练和验证数据 | 继续处理或训练 |
| `prep.rules` | 具备 `transform` 能力的预处理器 | 用同一组规则转换新表 |
| `fit.fitted` | 具备 `predict` 能力的模型 | 预测新数据 |
| `fit.predictions` | 与原表同类型的表格 | 查看、评估、合并或再次训练 |

在 Python 中运行到 `fit` 可以取得完整训练结果。它保留本次训练的数据，以便按需生成预测表。只想保留模型时，直接运行到 `fit.fitted`。

当「预测验证集」的输入写成 `fit` 或 `fit.fitted` 时，执行器会读取 `fit.predictions`，并保留工作流 JSON 中的输入写法。

## Python 和 TypeScript 共用端口声明

在仓库根目录执行 `python -m package.nodes.ports`，可以得到当前环境的端口 JSON。它从[拼图注册表](../package/nodes/catalog.py)生成，不读取数据集。执行器检查工作流中目标依赖的连线，前端可以调用 [canConnect](../package/frontend/ports.ts) 筛选可连接的出口。

输入可以接受多种类型。输出各有一个类型。没有指定出口时，训练拼图默认给出模型，划分拼图需要明确指定切片。只有单个出口时，端口声明中用 `output` 标记它，工作流中仍直接写拼图 ID。

```python
from package.nodes.ports import port_catalog

print(port_catalog()["table.Fit@1"]["outputs"])
```

用 Node.js 24 运行 `node --experimental-strip-types --test package/frontend/ports.test.mjs`。测试会调用当前的 Python，读取真实的端口声明。可通过 `GML_PYTHON` 指定解释器。

## 读取拼图目录

在项目根目录运行 `python -m package.nodes.editor`，可以查看画布使用的完整目录。每块拼图的 `contract` 与端口声明一致。画布从 `inputLabels` 和 `outputLabels` 读取端口名称，从 `params` 读取参数和选项。

目录只列出当前 Python 环境可用的拼图。安装 sklearn 后，数据集选项来自该环境的 `sklearn.datasets`。生成目录不会读取本地表或下载数据集。

```python
from package.nodes.editor import editor_catalog

catalog = editor_catalog()
print(catalog["table.Split@1"]["outputLabels"])
print(catalog["table.Merge@1"]["multipleInputs"])
```

第一行列出两张数据切片的出口。第二行的 `{"tables": 2}` 表示「合并列」至少需要两张表。

## 编辑工作流草稿

[工作流编辑函数](../package/frontend/workflow.ts)使用目录中的端口声明检查连线。`parseWorkflow` 允许入口暂时留空。已有的连线必须能找到上游出口，且不能形成循环。内置拼图之间的端口类型需要匹配。连接[自定义拼图](custom-pieces.md)时，如果声明的类型有差异，输入旁会显示提示，仍可运行。声明为 `Any` 的端口接受任意类型。

- `links` 把输入引用展开成连线。单出口写成拼图 ID，例如 `source`。指定出口时使用 `split.second` 这样的引用。
- `connect` 接入或替换一条连线。「合并列」按数组顺序接收多张表。指定下标可替换其中一张，省略下标则追加。
- `disconnect` 断开一条连线。`removeBlocks` 同时移除指定拼图、对应的布局和关联连线。

上述编辑操作都返回新的工作流，原对象可用于撤销。参数取值和运行所需的输入由 Python 执行器检查。在项目根目录运行 `node --experimental-strip-types --test package/frontend/*.test.mjs` 可以验证接线行为。
