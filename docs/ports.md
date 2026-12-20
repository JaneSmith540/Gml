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
