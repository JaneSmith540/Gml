# 拼图如何声明输入和输出

每个出口声明一种对象。数据对象（`Data`）描述传递的内容，模型对象（`Model`）描述计算组件或已就绪的模型。同一块拼图可以同时输出两类对象。例如，「处理特征」输出处理后的数据和学到的预处理规则。

## 数据按格式和模态接线

`format` 表示数据结构。原表、切片和预测表都使用 `Table` 格式，预测结果也可以选列、合并，再用于下一次训练。

| 格式 | 示例 |
|---|---|
| `Table` | Polars 表格和切片 |
| `Matrix` | 二维 NumPy 数组 |
| `SparseMatrix` | 二维 SciPy 稀疏矩阵 |
| `Scalar` | 单个数值或文本 |

```python
from package.shared.protocol.data import Data

print(Data("Table").to_dict())
print(Data.from_object(42).format)
```

可选的 `modalities` 表示这份数据同时包含哪些[模态](../package/shared/ml/modalities.py)。入口没有指定模态时只检查格式。指定后，出口必须提供完整的模态组合，顺序不限。多一种、少一种或没有声明都不能通过内置拼图的检查。

```python
from package.shared.protocol.data import Data

pair = Data("Tensor", modalities=("image", "text"))
print(pair.accepts(Data("Tensor", modalities=("text", "image"))))  # True
print(pair.accepts(Data("Tensor", modalities=("image",))))  # False
```

内置表格和处理后的特征声明 `tabular`。表格中有图片路径或时间列时，输入仍是表格。拼图可以用 `Data.from_object(value, formats={Image: "Image"})` 扩展格式识别。识别格式不复制数据，也不推断内容模态。

## 模型按角色、状态和能力接线

| 字段 | 入口如何检查 | 示例 |
|---|---|---|
| `role` | 声明时要求角色相同 | `estimator` 预测器、`transformer` 预处理器、`loss` 损失函数、`optimizer` 优化器 |
| `state` | 区分定义 `definition` 和已就绪的对象 `ready` | 预测入口需要已就绪的模型 |
| `provider` | 仅在组件依赖特定模型库时填写 | `sklearn` |
| `capabilities` | 出口须具备入口要求的全部能力，可以多提供能力 | `predict`、`transform` |

入口省略角色、状态或模型库时，对应字段不参与检查。入口指定了某个值时，内置出口必须明确提供相同的值。检查按出口逐一进行，不会因上游是组合拼图或镜像而放宽。

```python
from package.shared.protocol.model import Model

predict = Model("predict", state="ready")
trained = Model("predict", "transform", role="estimator", state="ready")
print(predict.accepts(trained))  # True
print(predict.accepts(Model("predict", state="definition")))  # False

loss = Model(role="loss", state="definition")
print(loss.accepts(Model(role="optimizer", state="definition")))  # False
```

`Model.from_object(obj)` 只检查方法名，可以传入 `extra=("sample",)` 检查额外的方法。即使对象有 `predict` 方法，也无法据此断定已经训练完成。就绪状态由提供对象的拼图声明。具体输入的列、形状和实际对象仍由执行函数检查。

上例展示接线规则。声明损失函数或优化器不会自动安装对应模型库，也不会在「训练模型」中增加新的输入。

### 为什么模型定义不能用来预测

「定义模型」将算法和参数一起交给「训练模型」的「模型定义」入口。模型定义和训练好的模型都属于模型对象，状态不同。

| 出口 | 状态 | 可以连接 |
|---|---|---|
| 定义模型的「模型定义」 | `definition` | 训练模型 |
| 训练模型的「训练好的模型」 | `ready`，具备 `predict` 能力 | 预测新数据 |

例如，树深上限为 6 的随机森林定义只描述怎样创建模型。随机森林从训练表中学到每棵树的分支规则后，才能预测新数据。

### 不同训练入口可以要求不同组件

表格训练接收数据和可选的预测器定义。另一个训练入口可以单独要求网络、损失函数和优化器定义，并要求它们来自指定的模型库。例如，损失函数与优化器都处于 `definition` 状态，仍须按各自的角色接线。

[组件接线测试](../tests/test_component_ports.py)用简单的 Python 对象模拟第二种入口。两次训练共用组件定义，分别创建权重，每个优化器只绑定自己的权重。测试还检查漏接、角色接反和模型库不匹配。这些测试组件不会出现在拼图库中。

## 执行时取哪个出口

内置短名由 [Ports](../package/shared/protocol/ports.py) 按入口和出口分别展开。`Fitted` 入口要求 `ready` 和 `predict`，允许不同来源的预测器。`Fitted` 出口还声明 `estimator` 角色。「模型镜像」和原训练拼图使用相同的出口声明。工作流仍只保存上游引用或镜像的对象 ID。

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

[工作流编辑函数](../package/frontend/workflow.ts)使用目录中的端口声明检查连线。`parseWorkflow` 允许入口暂时留空。已有的连线必须能找到上游出口，且不能形成循环。内置拼图之间的端口类型需要匹配。连接[自定义拼图](custom-pieces.md)时，如果声明的类型有差异，输入旁会显示提示，仍可运行。自定义出口没有提供的扩展字段按未知处理，原有的格式和能力仍会核对。声明为 `Any` 的自定义端口接受任意类型。

- `links` 把输入引用展开成连线。单出口写成拼图 ID，例如 `source`。指定出口时使用 `split.second` 这样的引用。
- `connect` 接入或替换一条连线。「合并列」按数组顺序接收多张表。指定下标可替换其中一张，省略下标则追加。
- `disconnect` 断开一条连线。`removeBlocks` 同时移除指定拼图、对应的布局和关联连线。

上述编辑操作都返回新的工作流，原对象可用于撤销。参数取值和运行所需的输入由 Python 执行器检查。在项目根目录运行 `node --experimental-strip-types --test package/frontend/*.test.mjs` 可以验证接线行为。
