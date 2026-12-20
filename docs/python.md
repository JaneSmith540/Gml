# 用 Python 调用拼图

在[项目环境](../README.md#打开工作流画布)中，可以直接使用[拼图函数](../package/runtime/steps.py)。每行赋值对应一块拼图。变量表示计算结果，属性表示选中的出口。

```python
from package.runtime import steps as ml

source = ml.sklearn_dataset(dataset="load_iris")
split = ml.split_table(source, target="target")
prep = ml.prepare_table(split.first, split.second)
fit = ml.fit_table(prep.prepared, algorithm="tree")
report = ml.evaluate_table(fit.predictions)
```

在 Python 解释器里查看 `report.metrics` 可以看到评分。要预测另一份数据，调用 `ml.infer_table(data=other, model=fit.fitted)`，其中 `other` 是含有所需特征列的表格。

## 读写本地文件

在脚本中调用 `ml.read_table(file="样本.csv")` 从当前工作目录读表。通过环境变量 `GML_DATA_DIR` 可以指定其他目录。名称只填文件名，例如 `样本.csv`。

要执行 `ml.export_table(data=source, filename="结果.csv")`，先把环境变量 `GML_OUTPUT_DIR` 设为已有的导出目录。已有的同名文件会保留，导出时会提示更换文件名。
