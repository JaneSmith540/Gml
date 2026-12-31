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

用 `ml.feature_importance(fit.fitted)` 读取这棵树的特征重要性。也可以用 `ml.feature_importance(fit.fitted, split.second, method="permutation")` 在验证表上[计算置换重要性](workflows.md#计算特征重要性)。两种方法都返回按重要性降序排列的表格。

## 读写本地文件

在脚本中调用 `ml.read_table(file="样本.csv")` 从当前工作目录读表。通过环境变量 `GML_DATA_DIR` 可以指定其他目录。名称只填文件名，例如 `样本.csv`。

要执行 `ml.export_table(data=source, filename="结果.csv")`，先把环境变量 `GML_OUTPUT_DIR` 设为已有的导出目录。已有的同名文件会保留，导出时会提示更换文件名。

## 调用自定义拼图

先按[自定义拼图](custom-pieces.md)加载「添加行号」，然后调用 `ml.custom("custom.AddRowIndex@1", data=source, start=1)`。第一个参数指定拼图标识和版本，后续输入和参数遵循该版本的声明。画布只会查找服务启动时加载的拼图。

## 从工作流生成脚本

[generate_python](../package/runtime/python_view/generate.py) 按依赖顺序为每块拼图生成一条赋值语句。生成时不读数据，也不运行拼图。

```python
from package.runtime.python_view import generate_python

graph = {"schemaVersion": 1, "nodes": {
    "source": {"type": "dataset.File@1", "params": {"file": "样本.csv"}},
    "head": {"type": "table.FirstRows@1", "inputs": {"data": "source"}, "params": {"count": 3}},
}}
print(generate_python(graph))
```

普通拼图 ID 直接用作变量名。遇到保留字、短横线、数字开头等情况，生成器会使用 `gml_id_` 加上 ID 的 UTF-8 十六进制表示。多表入口用有序列表，例如 `ml.merge_columns(tables=[a, b])`。

脚本需要安装 GML 和工作流用到的可选依赖。脚本会从头到尾执行所有语句，包括数据下载和文件导出。运行前请检查所有分支，补全未连接的入口，并核对文件名和读写目录。

## 把 Python 转回工作流

[parse_python](../package/runtime/python_view/parse.py) 只解析源代码，不会执行其中的语句。将原工作流传给 `base` 可以保留同一 ID 的位置，以及同类型拼图的名称和入口数量。

```python
from package.runtime.python_view import parse_python

text = """from package.runtime import steps as ml

source = ml.read_table(file="样本.csv")
head = ml.first_rows(source, count=3)
"""
graph = parse_python(text)
edited = parse_python(text.replace("count=3", "count=5"), base=graph)
print(edited["nodes"]["head"]["params"])
```

- 首条语句使用 `from package.runtime import steps as ml`。每次赋值定义一个新变量，先写上游，再写下游。
- 输入可以按顺序传入，也可以写成 `data=source`。其他参数要写名称。值支持文本、有限数字、布尔值、`None`、列表和字符串键字典。
- 导入只接受 GML 拼图调用。其他导入、循环、函数定义和动态计算不在转换范围内。
- 源代码上限为 512 KiB。转出的工作流仍受 256 KiB 和 256 块拼图的限制。

## 复用一份模型定义

`define_model` 把算法和参数保存在一起。下面两次训练使用同一份随机森林定义，分别在鸢尾花和葡萄酒数据上拟合，各自保留训练结果。

```python
from package.runtime import steps as ml

iris = ml.sklearn_dataset(dataset="load_iris")
wine = ml.sklearn_dataset(dataset="load_wine")
forest = ml.define_model(algorithm="forest", max_depth=6, seed=42, kwargs={"n_estimators": 60})
first = ml.fit_table(data=iris, definition=forest, target="target")
second = ml.fit_table(data=wine, definition=forest, target="target")
```

接入 `definition` 时，`fit_table` 中原有的 `algorithm`、`max_depth`、`seed` 和 `kwargs` 仍会随画布导出。断开连线后，这些参数才会重新生效。

## 保留对象引用

Python 视图用 `ml.data_object(object_id=...)` 和 `ml.model_object(object_id=...)` 表示数据镜像和模型镜像。把脚本应用回同一工作台时，镜像仍使用原来的版本。脚本只含对象 ID，不能脱离保存对象的工作台单独执行这些调用。详见[对象栏](canvas.md#用对象栏复用数据和模型)。

## 保留脚本注释

```python
# 检查样本
from package.runtime import steps as ml

# 读取本机文件
source = ml.read_table(file="样本.csv")  # 每行一笔交易
# 先检查表头和前三行
head = ml.first_rows(source, count=3)
```

把脚本应用到画布后，拼图前的注释和行尾注释会随拼图一起复制或删除。修改参数后再打开 Python，注释依然保留。生成器将跨行调用整理为一行，把调用内部的注释按顺序放在这行之前。只改注释可以复用已计算的结果。

在 JSON 中，拼图的 `comments.before` 是前置注释列表，`comments.inline` 是行尾注释。工作流的同名字段对应导入语句，`comments.after` 保存脚本末尾的注释列表。每条注释以 `#` 开头，只占一行。脚本使用 UTF-8 编码。
