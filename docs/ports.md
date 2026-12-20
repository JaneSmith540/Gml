# 拼图如何声明输入和输出

## 数据按结构分类

原表、切片和预测表都是 `Data("Table")`。例如，合并列只需要知道输入是表格。预测结果也可以选列、合并，再用于下一次训练。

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
