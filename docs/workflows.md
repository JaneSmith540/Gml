# 用 Python 完成机器学习工作流

先按[安装说明](../README.md#打开工作流画布)准备环境。下文示例既可以单独调用拼图，也可以通过工作流的输入和输出引用组合拼图。需要从画布生成脚本时，请看[画布与 Python 互转](python.md)。

| 要完成的任务 | 示例 |
|---|---|
| 读取与查看 | [本地表格](#读取本地表格) · [列概览](#查看列概览) · [sklearn 数据集](#使用-sklearn-数据集) |
| 整理表格 | [选列与改名](#选列与改名) · [文本相似度](#逐行比较两列文本) · [特征表达式](#用表达式创建特征) · [按行追加](#按行追加两张表) · [合并列](#合并列) |
| 划分数据 | [选择出口](#划分数据并选择出口) · [K 折和时间滚动窗口](#k-折和时间滚动窗口) |
| 训练与验证 | [提取特征](#提取特征) · [处理特征](#处理特征) · [训练](#训练模型) · [预测](#预测验证集或另一张表) · [评估](#评估模型) · [特征重要性](#计算特征重要性) · [逐折评分](#逐折训练和评分) |
| 交付结果 | [导出文件](#导出文件) · [提交自检](#导出前核对提交文件) · [保存工件](#分别保存数据模型和评估结果) |
| 检查工作流 | [运行到指定拼图](#运行到指定拼图) · [检查连线](#拼图可以连接哪些输入) · [检查引用和顺序](#检查一条工作流) |

## 读取本地表格

在项目根目录的 Python 3.11 虚拟环境里运行 `python -m pip install -e .`。下面的示例在临时目录中写入一张两行的表。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from package.nodes.file.execute import read_table
from package.nodes.file.preview import preview

with TemporaryDirectory() as folder:
    path = Path(folder) / "样本.csv"
    path.write_text("编号,分数\n0007,12\nNA,8\n", encoding="utf-8")
    table = read_table(directory=folder, file=path.name, text_columns="编号")

print(preview(table, limit=2)["rows"])
```

结果是 `[['0007', 12], ['NA', 8]]`。读取自己的数据时，给 `directory` 传入数据目录，给 `file` 传入单个文件名。支持带表头的 UTF-8 CSV、TSV、Parquet、JSONL 和图片 ZIP。图片 ZIP 可用于[图像分类](#图像分类)、[图像回归](#图像回归)、[图文联合分类](#图文联合分类)和[图文联合回归](#图文联合回归)。只有 CSV 和 TSV 支持用 `text_columns` 指定文本列，列名之间用逗号分隔。

`preview` 默认返回前 25 行。用 `offset` 指定跳过的行数，`limit` 指定每页 1 到 100 行。统计值覆盖整张表，预览不会截断下游要用的原始数据。

## 查看列概览

运行后，在数据预览中点击「列统计」，再点击「自定义概览」选择列和指标。每个数据列占一行。可以[下载概览或存入对象栏](canvas.md#自定义列概览)，用镜像把概览表接到其他拼图。打开保存的画布时，工作台会移除独立的「查看列概览」拼图和相关连线。如果下游需要概览表，请重新连接概览的镜像。

```python
import polars as pl
from package.shared.profile import overview

data = pl.DataFrame({"城市": ["杭州", "成都", "杭州"], "分数": [10.0, None, 30.0]})
print(overview(data).select("列名", "空值数", "唯一值数", "平均值").rows())
```

「分数」有 1 个空值，另两个数的平均值是 20。统计时把浮点数 `NaN` 也算作空值，计算唯一值数时跳过空值。文字列不计算平均值。

## 选列与改名

用 `table.SelectColumns@1` 从 `data` 选出需要的列。每一对先写原列名，再写新列名。两者相同就保留原名。列的顺序由列表决定，省略 `columns` 时保留整张表。

```python
import polars as pl
from package.nodes.select.execute import select_columns

data = pl.DataFrame({"编号": ["007"], "分数": [80], "备注": ["已核对"]})
columns = {"pairs": [["分数", "score"], ["编号", "编号"]]}
print(select_columns(data, columns=columns).rows())
```

结果为 `[(80, '007')]`，两列依次是 `score` 和「编号」。选列或改名会保留切片的原行号。要让每一折都使用相同的新列，请在「划分数据」之前选列。在切片上改列时，后续处理只使用当前切片。

## 算法处理

1. 在「sklearn 内置数据集」中选择鸢尾花。选中数据集拼图，点击「添加拼图」，搜索 `KMeans`，选择「算法处理」。
2. 选择任务「聚类」和算法「K 均值」，把「簇数」设为 3。默认排除上游指定的目标列或名为 `target` 的列。其他标签、编号等列要手动排除。
3. 点击「运行至此」。结果表的「簇编号」是算法分出的组号，与原有的品种编号没有固定对应关系。

在「搜索算法」中输入中文名或类名，可以跨任务查找。拼图默认显示算法名。自定义拼图名称后，切换算法仍会保留该名称。切换算法会清空上一种算法的参数，撤销时一并恢复。每次运行只在输入表上拟合，输出结果表。如果后续还要评估预测效果，先划分数据，避免使用验证集学习特征。各算法的输入和结果见[算法处理清单](sklearn-operations.md)。

## 逐行比较两列文本

核对两份商品清单时，先把要比较的名称放在同一行。在「添加拼图」中搜索「文本匹配」，选择「文本相似度」（`table.TextSimilarity@1`）。选好两列非空文本，点击「运行至此」。结果保留原表和行序，追加「相似度」和「是否匹配」。

| 第一列文本 | 第二列文本 | 相似度（约） | 默认阈值 0.8 下是否匹配 |
|---|---|---|---|
| Ａ４ 复印纸 | a4 复印纸 | 1 | 是 |
| 苹果 | 苹果汁 | 0.775 | 否 |
| 自行车 | 单车 | 0.258 | 否 |

「匹配阈值」可设为 0 到 1 之间的数。相似度大于或等于阈值时标为匹配。把阈值调到 0.7 后，「苹果」与「苹果汁」也会标为匹配。分数衡量字面重合程度，含义相近的词也可能得分很低。建议先用已核对过的样本试选阈值。

```python
import polars as pl
from package.runtime import steps as ml

data = pl.DataFrame({"原名": ["苹果"], "候选": ["苹果汁"]})
result = ml.text_similarity(data, left_column="原名", right_column="候选", threshold=0.7)
print(result["是否匹配"].to_list())
```

结果为 `[True]`。只比较同一行的两个值，不会从其他行查找候选项。如果输入表已有「相似度」或「是否匹配」列，请先用「选列与改名」更名。

## 用表达式创建特征

用「自定义特征」给表格加一列，或单独查看一个统计值。工作流类型为 `table.Expression@1`，`data` 接入的表在表达式里叫 `df`。

```python
import polars as pl
from package.nodes.expression.execute import expression

data = pl.DataFrame({"sepal width (cm)": [3.5, 3.0], "target": [0, 1]})
extra = expression(data, expression='df["加五"] = df["sepal width (cm)"] + 5')
print(extra["加五"].to_list())
print(expression(extra, expression='df["target"].sum()').item())
```

新增列的值为 `[8.5, 8.0]`。第二次计算得到一张只有一行一列的表，值为 `1`。赋值保留原表的其他列，单独写 `df["加五"]` 只返回这一列。每块拼图处理一行表达式，多步操作可以串联。

表达式支持取列、算术、比较、`fill_null()`、`sum()`、`mean()` 等列方法，按 Polars 的规则计算。这里只解释支持的 Python 写法，不能导入库或运行脚本。

逐行计算的特征可以放在「划分数据」之前。使用均值等整列统计量时，注意避免验证行影响训练。需要逐折学习填充值时，请用「处理特征」。给另一张表预测前，也要为它计算相同的特征。

## 按行追加两张表

假设两个月的记录分别保存在两张表里，列的顺序不同。用「按行追加」按列名对齐，第一张表的记录在前，第二张表的记录在后。

```python
import polars as pl
from package.nodes.stack.execute import stack_tables

january = pl.DataFrame({"编号": ["007"], "金额": [12]})
february = pl.DataFrame({"金额": [15], "编号": ["009"]})
print(stack_tables(january, february).rows())
```

结果是 `[('007', 12), ('009', 15)]`。工作流中使用 `table.Stack@1`，把两张表接到 `left` 和 `right`。默认要求列名相同。需要保留两张表各自独有的列时，将 `allow_missing` 设为 `true`，缺少的值会留空。重复行会保留。

## 使用 sklearn 数据集

在同一个虚拟环境运行 `python -m pip install -e ".[sklearn]"`。只读本地表格时可以跳过这一步。

```python
from package.nodes.sklearn.definition import FUNCTIONS
from package.nodes.sklearn.execute import sklearn_dataset
from package.nodes.sklearn.preview import preview

print(FUNCTIONS["make_moons"]["signature"])
flowers = sklearn_dataset(dataset="load_iris")
print(preview(flowers, limit=1)["rows"])
moons = sklearn_dataset(dataset="make_moons", kwargs={"n_samples": 40, "random_state": 7})
print(moons.shape)
```

鸢尾花表有 150 行、5 列。最后一列 `target` 保留原始标签。第二次调用生成 40 行、3 列的表。

用 `list(FUNCTIONS)` 查看当前环境能转成表格的函数。加载函数清单时不会下载数据。`load_*` 读取内置样本，`make_*` 按参数生成数据，`fetch_*` 在调用时可能联网。通用下载、任意路径读取、原始图像和超大稀疏矩阵入口暂不开放。

## 运行到指定拼图

在 Python 脚本里可以[直接调用拼图函数](python.md)。需要按工作流中的连线执行时，使用下面的 `run` 接口。

装好 sklearn 可选依赖后，试着从 150 行鸢尾花数据中取出前 3 行。

```python
from package.nodes.first_rows.preview import preview
from package.runtime.engine import run
from package.shared.protocol.workflow import decode

graph = decode("""
{
  "schemaVersion": 1,
  "nodes": {
    "flowers": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
    "sample": {"type": "table.FirstRows@1", "inputs": {"data": "flowers"}, "params": {"count": 3}}
  }
}
""")
rows = run(graph, target="sample")
print(preview(rows)["rows"])
```

`target` 指定运行到哪块拼图。选 `sample` 时，Dask 会先读取鸢尾花表，再取前 3 行。把 `count` 改成 5，就会得到 5 行。选 `flowers` 时，只读取原表，返回全部 150 行。

要换成自己的表，把 `flowers` 的定义改成 `{"type": "dataset.File@1", "params": {"file": "样本.csv"}}`，再调用 `run(graph, target="sample", directory="数据目录")`。目录由调用方指定，工作流只保存文件名。

## 划分数据并选择出口

「划分数据」使用 sklearn。安装 `.[sklearn]` 后，运行以下示例。第一块拼图读取鸢尾花，第二块按类别分层划分。两张表分别从 `cut.first` 和 `cut.second` 传出。

```python
from package.runtime.engine import run
from package.shared.protocol.workflow import decode

graph = decode("""
{
  "schemaVersion": 1,
  "nodes": {
    "flowers": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
    "cut": {
      "type": "table.Split@1",
      "inputs": {"data": "flowers"},
      "params": {"target": "target", "test_size": 0.2, "seed": 42}
    },
    "again": {"type": "table.Split@1", "inputs": {"data": "cut.second"}},
    "both": {"type": "table.Stack@1", "inputs": {"left": "cut.first", "right": "cut.second"}}
  }
}
""")
parts = run(graph, target="cut")
print(parts.first.height, parts.second.height)
print(run(graph, target="again.second").height)
print(run(graph, target="both").height)
```

第一次划分得到 120 行和 30 行。再划分第二张表，`again.second` 得到 6 行。运行到 `both` 时，同一次划分的两份结果按顺序追加，共 150 行，行序可能与原表不同。

目标列默认留空，未标注的表也能直接划分。填写 `target` 后，`task` 可选 `auto`、`classification` 或 `regression`。分类时尽量保持各类别的比例。切片的 `row_ids` 从 1 开始，继续划分或取前几行仍对应原表的行号。按行追加会生成一张新表。

## K 折和时间滚动窗口

仍然使用「划分数据」。把上例中 `cut` 的参数换成 `{"method": "kfold", "folds": 5, "fold": 2, "target": "target"}`，两个出口都会给出第 2 折的数据。`folds` 是总折数，`fold` 是当前折号，默认从第 1 折开始。

要逐折查看数据，可以在 Python 中复用同一份分折结果。

```python
from package.nodes.sklearn.execute import sklearn_dataset
from package.nodes.split.execute import split_table

data = sklearn_dataset(dataset="load_iris")
result = split_table(data, method="kfold", folds=5, target="target")
for number in range(1, result.folds + 1):
    part = result.for_fold(number)
    print(number, part.first.height, part.second.height)
```

每折切片一有 120 行，切片二有 30 行。5 折结束后，每行恰好进入过一次切片二。查看切片时显示当前折。将这两个出口按顺序接入「处理特征」后，可以[逐折训练和评分](#逐折训练和评分)。

需要滚动验证时可选择 `method="time_rolling_window"`。请事先按时间从早到晚排列，拼图按输入行序移动窗口。假设有 11 行，分成 3 折。

| 折号 | 切片一（历史行） | 切片二（后续行） |
|---|---|---|
| 1 | 1–5 | 6–7 |
| 2 | 3–7 | 8–9 |
| 3 | 5–9 | 10–11 |

两张切片的长度各自保持不变。最早的 5 行只用于历史窗口，不进入切片二。

## 提取特征

想让随机森林读取商品图片和描述，可以先把两列转换为数值表。在「添加拼图」中搜索「提取特征」（`table.ExtractFeatures@1`）。只看特征时无需训练模型。

1. 把数据表接到「学习规则的数据」。做验证时，先「划分数据」，把两张切片分别接到第一个和第二个入口。
2. 选择图片列、文本列或两者。训练时还要指定目标列，已在「划分数据」中选好时会自动沿用。目标和其他未选列都不会进入特征表。
3. 按用途选择出口。

| 出口 | 用法 |
|---|---|
| 处理后的特征 `prepared` | 默认出口。接到「训练模型」，将输入模态设为「表格」，选择相应算法，例如「多分类」中的随机森林分类器。也可以先接「处理特征」再训练。 |
| 特征表 `train` | 第一张表的数值特征，行序不变。可以查看、下载或接到「导出文件」。此表不含目标和处理规则。 |
| 已学到的处理规则 `rules` | 保存后可通过 `.transform(data)` 转换新表。训练好的模型也会保留这套规则，预测时直接提供同名的原始图片列和文本列。 |

图片列使用 JPEG 或 PNG 内容，每张图片缩放为 16 × 16，输出 768 个取值在 0 到 1 之间的 RGB 像素。文本列使用单字和相邻双字的 TF-IDF，最多输出 512 列。只从第一张表学习词表。逐折训练时，每折单独学习，验证表中的新字不会增加特征列。

```python
import polars as pl
from package.runtime import steps as ml

data = pl.DataFrame({"留言": ["甲乙", "甲"]})
features = ml.extract_features(data, text_column="留言")
print(features.train.shape)
print(features.rules.transform(pl.DataFrame({"留言": ["丙"]})).row(0))
```

第一行输出 `(2, 3)`，三个特征对应「甲」「乙」「甲乙」。新留言「丙」没有命中词表，第二行输出 `(0.0, 0.0, 0.0)`。

## 处理特征

给「处理特征」接一张表，即可填补缺失值、编码类别并缩放数值。做验证时，把 `cut.first` 接到 `data`，`cut.second` 接到 `other`。填补值、类别列表和缩放范围都从第一张表学习。第二张表不参与拟合。

「默认设置」决定各列的处理方式。数值列默认用中位数填补，类别列默认用最常见的类别填补。填补后再按「标准化方法」处理数值列。类别列只做填补和独热编码。

将「类别列填补」设为「无」可以保留缺失值。也可以在「按列设置」中单独把某列的「缺失值」设为「无」。例如，训练表中的城市有杭州和成都，城市为空时，这两个编码列都留空。如果预测表中出现训练时没有见过的城市，这两个编码列都为 0。训练时整列为空则保留一个同名空列。部分模型需要先填补缺失值才能运行。

### 只处理指定的列

例如，只想给「价格」填补缺失值并缩放到 0 至 1，保留「库存」的原值和空值，可以按以下步骤设置。

1. 在「默认设置」中，将「数值列填补」设为「不填补」，将「标准化方法」设为「无」。
2. 在「按列设置」中选「价格」，将「缺失值」设为「中位数」，将「标准化」设为「Min-Max（0 至 1）」。
3. 若还想把「城市」中的空值单独编码，选「城市」，将「缺失值」设为「单独作为一类」。

每列的两项设置互相独立。选择「默认」会跟随默认设置。点击列名旁的 × 可以移除这一列的设置。目标列和忽略的列不能单独设置。只读到 CSV 表头时，填补选项按数值列和类别列分组。运行后，界面只显示适合该列的选项。

```python
import polars as pl
from package.nodes.prepare.execute import prepare_table

data = pl.DataFrame({
    "价格": [10, 20, None],
    "库存": [4, None, None],
    "城市": ["甲", "乙", None],
})
features = prepare_table(
    data,
    numeric="keep",
    standardize=False,
    column_rules={
        "价格": {"fill": "median", "scaling": "minmax"},
        "城市": {"fill": "constant"},
    },
)
print(features.train["价格"].to_list())  # [0.0, 1.0, 0.5]
print(features.train["库存"].to_list())  # [4.0, None, None]
```

数值列的 `fill` 可选 `median`、`mean`、`zero`、`keep`，类别列可选 `most_frequent`、`constant`。数值列的 `scaling` 可选 `zscore`、`minmax`、`none`。要为一列写公式，请用 `{"formula": "x - mean"}`，不要同时填写 `scaling`。省略的选项沿用默认设置。

选择「不填补」时，标准化会跳过空值，结果中仍保留空值。如果训练表中整列都缺失，无法计算均值等统计量，请先填补或将标准化设为「无」。部分模型不接受空值，请在训练前为相应列选择填补方式。

如果算法无法处理特征中的缺失值，画布会提示出错的拼图、算法和缺失数量最多的 5 列。点击「去处理特征」可以回到直接相连的「处理特征」，在「按列设置」中修改填补方式后再训练。预测新数据时也可以补齐新表中的缺失值，再用原模型预测。提示中的数量按当前输入表或当前折统计。

### 标准化方法

| 标准化方法 | 对每个数值列的处理 | Python 参数 |
|---|---|---|
| Z-score（默认） | 减去均值，再除以标准差。常量列变为 0 | 使用默认值 |
| Min-Max（0 至 1） | 按第一张表的最小值和最大值缩放，第二张表的值可能超出这个范围 | `minmax=True` |
| 无 | 不改变数值，填补方式仍然生效 | `standardize=False` |
| 自定义 | 将「标准化公式」应用到每个数值列 | `formula="(x - mean) / std"` |

选择「自定义」后，在「标准化公式」中填写一行算式。例如，`2 * (x - min) / (max - min) - 1` 将第一张表的非常量列缩放到 −1 至 1。

- `x` 是填补后的当前数值。`mean`、`std`、`min`、`max`、`median` 分别是这一列的均值、总体标准差、最小值、最大值和中位数。每折只用训练行计算这些统计量。
- 公式必须包含 `x`，可用数字、加减乘除和括号，最多 256 个字符。常量列的标准差为 0，直接除以它会报错。可改用 `(x - mean) / (std + 1e-8)`。
- 切换到其他方法会移除公式。若误切换，可点击「撤销」恢复。

```python
import polars as pl
from package.nodes.prepare.execute import prepare_table

data = pl.DataFrame({"金额": [10, 20, 30], "城市": ["甲", "乙", "甲"], "销量": [2, 3, 5]})
other = pl.DataFrame({"城市": ["丙"], "金额": [50]})
features = prepare_table(data, other, target="销量", minmax=True)
print(features.train.shape)
print(features.valid["金额"].to_list())
```

训练表有 3 行、3 个特征。目标列「销量」保留在原表中。金额 50 超出了训练时的 10 到 30，按相同范围缩放后得到 `2.0`。新类别「丙」在已有城市特征上的值全为 0。把 `features` 再接入 `table.Prepare@1` 可继续处理。

## 训练模型

「训练模型」接收一张表或一份处理后的特征。可把验证表直接接到「验证数据」入口（`other`）。如果已经在「提取特征」或「处理特征」中接入第二张表，就不需要重复接入。下面的工作流用第一张切片训练决策树，第二张切片只按训练时学到的规则处理。

```python
from package.runtime.engine import run

graph = {
    "schemaVersion": 1,
    "nodes": {
        "raw": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
        "cut": {"type": "table.Split@1", "inputs": {"data": "raw"}, "params": {"target": "target"}},
        "features": {"type": "table.Prepare@1", "inputs": {"data": "cut.first", "other": "cut.second"}},
        "fit": {"type": "table.Fit@1", "inputs": {"data": "features"},
                "params": {"algorithm": "tree", "max_depth": 3, "kwargs": {"min_samples_leaf": 2}}},
    },
}
result = run(graph, target="fit")
print(type(result.fitted.model).__name__, result.prepared.train.shape)
```

输出为 `DecisionTreeClassifier (120, 4)`。原有的 `tree`（决策树）、`forest`（随机森林）和 `linear`（分类用逻辑回归，回归用线性回归）会根据任务选择模型。

在「训练模型」中手动选择任务，工作流会将选择写入 `params.task`。例如，给上例的 `fit` 增加 `"task": "multiclass"`，训练时就会检查目标列是否至少有三个类别。

| 预测任务 | `task` | 对训练目标列的要求 |
|---|---|---|
| 自动判断 | `auto` | 沿用原有的分类和回归判断规则 |
| 分类 | `classification` | 至少两个类别 |
| 二分类 | `binary` | 恰好两个类别 |
| 多分类 | `multiclass` | 至少三个类别 |
| 回归 | `regression` | 数值列 |
| 分位数回归 | `quantile` | 数值列 |
| 多标签分类 | `multilabel` | 至少两列，每列用 0 和 1 或布尔值表示一个标签 |
| 多目标回归 | `multioutput` | 至少两列，每列为数值，不能包含缺失值、无穷值或 NaN |
| 时间序列预测 | `forecasting` | 一个数值目标列，每条序列的时间须按固定间隔递增 |

「输入模态」写入 `params.modalities`，值为数组。模型必须同时支持选中的所有输入。图像和文本的顺序可以互换。

| 输入模态 | `modalities` | 可以选择的任务 |
|---|---|---|
| 表格 | `["tabular"]` | 分类、回归及其所有细分类型，也支持自动判断 |
| 文本 | `["text"]` | 单标签分类、二分类、多分类、单目标回归 |
| 图像 | `["image"]` | 同上 |
| 图像 + 文本 | `["image", "text"]` | 同上 |
| 时间序列 | `["time_series"]` | 时间序列预测 |

省略输入模态时，时间序列预测默认读取时间序列，其余新任务默认读取表格。旧工作流中 `text_classification`、`text_regression`、`image_classification`、`image_regression`、`image_text_classification` 和 `image_text_regression` 仍按原先的输入和任务运行。

点击「训练模型」中的「算法」。面板列出可用模型的数量，三个常用选项不重复计数。左侧可以按「集成学习」等类别浏览。输入中文名、类名、缩写或多个关键词即可搜索。按方向键移动，按回车键选中。再点一次「算法」框或按 Esc 键可以收起面板，保留原选择。

| 搜索内容 | 结果 |
|---|---|
| `表格 sklearn 多分类 rf` | 随机森林分类器 |
| `监督学习 集成学习 回归` | 用于回归的集成学习模型 |
| `knn 二分类` | K 近邻分类器 |
| `多目标回归 rf` | 能同时预测多列数值的随机森林回归器 |
| `逻辑回归` | 按模型名称查找逻辑回归。单独搜索「回归」只列回归任务的模型 |

「数据模态」显示模型直接接收的输入。选择「图像 + 文本」只会列出同时使用这两种输入的模型。尚未接入的模态会标为「暂未支持」。在面板中点任务名可进一步筛选。例如，随机森林分类器可以用于二分类、多分类和多标签分类。

指定「预测任务」后，算法面板只列出支持该任务的模型。面板内的搜索和筛选不会写入工作流。例如，在鸢尾花示例中，只搜索「二分类」并选择也支持多分类的模型，自动判断仍会按三个品种训练。若把「预测任务」改成「二分类」，运行时会提示训练数据中有三个类别。

选中算法后，在「模型参数」中调整常用项，展开「更多参数」可查看其余选项。例如，选择 `NuSVC`，将「核函数」改为「多项式」，即可调整「多项式次数」和「常数项」。改成线性核后，画布会移除不再生效的核参数。使用「常用」里的算法并自动判断任务时，面板只显示分类和回归共有的参数。

修改的值会写入 `kwargs`。点参数名旁的重置按钮可恢复单项默认值，「恢复默认值」会清空这份模型参数。切换算法会重置 `kwargs`，可点「撤销」恢复。在「分类」「二分类」「多分类」之间切换时保留模型参数。使用常用算法从分类切到回归时，只保留通用设置。

展开「编辑模型参数 JSON」可直接查看和修改 `kwargs`，也可以填写面板未列出的参数。比如将上例中训练拼图的 `params` 换成 `{"algorithm": "KNeighborsClassifier", "kwargs": {"n_neighbors": 3}}`，即可使用 3 个最近邻分类。同名设置以 `kwargs` 为准。

直接接入原表时，在训练拼图指定 `target`，通过 `exclude` 忽略编号等列。接入「处理特征」时，在处理特征之前选好目标和要忽略的列。

### 文本分类

例如，将客服留言分成物流、退款和发票三类。在「训练模型」中选择「分类」和「多分类」，输入模态选「文本」，将「文本列」设为「留言」，将「目标列」设为「类别」。工作流会保存 `"task": "multiclass"`、`"modalities": ["text"]`、`"text_column": "留言"` 和 `"target": "类别"`。

默认模型「字符 TF-IDF + 逻辑回归」按单字和相邻的两个字提取特征，中文无需预先分词。模型只用所选文本列预测类别，接入「处理特征」时也从原表读取。请先处理缺失或空白的留言。把训练好的模型接到「预测新数据」后，新表只需包含同名的「留言」列，就能得到预测类别和各类别的概率。

### 文本回归

例如，根据二手商品描述估算成交价。在「训练模型」中选择「回归」，输入模态选「文本」，将「文本列」设为「商品描述」，将「目标列」设为「成交价」。工作流中保存 `"task": "regression"` 和 `"modalities": ["text"]`。

默认模型「字符 TF-IDF + 岭回归」只读取所选文本列。可在「模型参数」中调整正则化强度 `alpha`，模型会自动选择适合稀疏文本特征的求解器。预测新商品时只需提供同名文本列，每行输出一个预测价格。有实际成交价时，可用「评估模型」查看平均绝对误差等指标。

### 图像分类

1. 把 JPEG 或 PNG 图片按类别分文件夹，打成一个 ZIP。例如，包中有 `圆形/01.jpg` 和 `三角形/02.png`。每张图片所在的直接父文件夹名就是类别。
2. 在「读取本地表格」中选择 ZIP。每张图片占一行，按相对路径排序，得到「文件名」「图片」「类别」三列。可直接接到「划分数据」，将目标列设为「类别」。
3. 在「训练模型」中选择「分类」，输入模态选「图像」。将「图片列」设为「图片」，将「目标列」设为「类别」。默认模型把图片缩放为 16 × 16 的彩色像素，用逻辑回归分类。适合先试验颜色和轮廓差异明显的图片。
4. 预测新图片时，把图片直接放在另一个 ZIP 的根目录。读取后将数据和模型接到「预测新数据」，将「保留的编号列」设为「文件名」，即可逐张查看预测类别和概率。

只读取未加密、采用存储或 Deflate 方式的图片 ZIP。每包最多 10000 张，图片解压后合计不超过 128 MiB。每张图片不超过 16 MiB 和 1600 万像素。已有 Parquet 表也可直接使用保存 JPEG 或 PNG 内容的二进制列。填写图片路径无法替代图片内容。

### 图像回归

例如，估计每张俯拍图片中草地覆盖率的百分数。把 JPEG 或 PNG 图片和一份 UTF-8 编码的 `labels.csv` 直接放在 ZIP 根目录。标签文件不超过 4 MiB，首行和示例数据如下。

```csv
文件名,目标值
01.jpg,32.5
02.png,76
```

文件名须包含扩展名，每张图片恰好对应一行。表格行序可以和图片顺序不同。图片大小和数量限制与[图像分类](#图像分类)相同。

在「读取本地表格」中打开 ZIP，在「训练模型」中选择「回归」，输入模态选「图像」。将「图片列」设为「图片」，将「目标列」设为「目标值」。也可以直接使用含图片二进制列和数值目标列的 Parquet 表。

默认模型「彩色像素 + 岭回归」用 16 × 16 的彩色像素估计数值，可在「模型参数」中调整正则化强度 `alpha`。预测新图时，ZIP 根目录只需放图片。在「预测新数据」中保留「文件名」，即可逐张核对结果。

### 图文联合分类

例如，图片是一张红色或蓝色的色卡，文字是商品名称。要分出红鞋、红帽、蓝鞋和蓝帽，模型需要同时读取图片和文字。

1. 按[图像分类](#图像分类)的方式将图片放入类别文件夹。在 ZIP 根目录加一份 UTF-8 编码的 `texts.csv`，大小不超过 4 MiB。每张图片对应一行非空文本。「文件名」填写 ZIP 内的相对路径，行序可以和图片顺序不同。

   ```csv
   文件名,文本
   红鞋/01.png,运动鞋
   红帽/01.png,遮阳帽
   蓝鞋/01.png,运动鞋
   蓝帽/01.png,遮阳帽
   ```

2. 用「读取本地表格」打开 ZIP，确认有「文件名」「图片」「类别」「文本」四列。也可以使用含图片二进制列、文本列和类别列的 Parquet 表。
3. 在「训练模型」中选择「分类」，输入模态选「图像 + 文本」。将「图片列」设为「图片」，「文本列」设为「文本」，「目标列」设为「类别」。默认模型用逻辑回归联合学习 16 × 16 的彩色像素和文本中的单字、相邻双字特征。
4. 预测时，将新图片和对应的 `texts.csv` 直接放在另一个 ZIP 的根目录。此时「文件名」只填 `01.png` 等文件名。将读取结果和已训练的模型接到「预测新数据」，保留「文件名」，即可核对每组图文的预测类别和各类别的概率。

### 图文联合回归

例如，根据印刷图样和纸张说明估算报价。把 JPEG 或 PNG 图片、`texts.csv` 和 `labels.csv` 放在同一个 ZIP 的根目录。两份 CSV 均使用 UTF-8 编码，每份不超过 4 MiB。每张图片在两份表中各占一行，按文件名匹配，行序可以不同。

`texts.csv` 记录每张图对应的文字。

```csv
文件名,文本
01.png,普通纸
02.png,加厚纸
```

`labels.csv` 记录已知的报价。

```csv
文件名,目标值
02.png,61
01.png,41
```

1. 用「读取本地表格」打开 ZIP，确认有「文件名」「图片」「目标值」「文本」四列。也可以使用含图片二进制列、文本列和数值目标列的 Parquet 表。
2. 在「训练模型」中选择「回归」，输入模态选「图像 + 文本」。图片列选「图片」，文本列选「文本」，目标列选「目标值」。默认算法使用岭回归，可在「模型参数」中调整正则化强度 `alpha`。
3. 预测时将新图片和对应的 `texts.csv` 放入另一个 ZIP 的根目录，省去 `labels.csv`。在「预测新数据」中保留「文件名」，即可逐张查看预测报价。

### 分位数回归

例如，想知道订单通常多久能送达，以及较慢的订单可能要等多久，可以同时预测配送耗时的中位数和第 90 百分位数。在「训练模型」中选择「分位数回归」。算法可选「分位数回归」或常用的「线性模型」，两者都调用 `QuantileRegressor`。

在「模型参数」里填写 `0.5, 0.9`。分位数必须大于 0、小于 1，不能重复。默认值 `0.5` 表示中位数。接入「定义模型」后，在上游模型拼图上选择 `QuantileRegressor` 并修改参数。

```json
{
  "algorithm": "QuantileRegressor",
  "kwargs": { "quantile": [0.5, 0.9], "alpha": 0.01 }
}
```

每个分位数单独拟合。预测表按填写顺序输出 `分位数_0.5` 和 `分位数_0.9`。不同分位数的预测值偶尔会交叉，GML 会保留原始结果。已有工作流若在普通回归下使用 `QuantileRegressor`，仍按单个分位数输出「预测值」，并沿用原有回归指标。

[示例工作流](../examples/quantile-regression.gml.json)使用 200 行模拟数据，留出 40 行验证。打开「评估模型」，保持「自动判断」，可以查看每个分位数的损失和它们的算术平均值。选择一列可只评估该分位数。分位数损失越小越好。例如，评估 0.9 分位数时，同样偏差下，低估的损失是高估的 9 倍。

### 多标签分类

一位顾客可以同时对图书和运动感兴趣，也可以对三个类别都不感兴趣。[示例工作流](../examples/multilabel-classification.gml.json)用模拟数据演示这种情况。每个标签单独占一列，1 表示感兴趣，0 表示不感兴趣。标签不能有缺失值。

| 顾客 | 图书 | 运动 | 数码 |
|---|---|---|---|
| 甲 | 1 | 1 | 0 |
| 乙 | 0 | 0 | 0 |

1. 在「划分数据」选择验证方式。目标列可以留空。指定一列用于分层时，划分只考虑这一列。
2. 在「处理特征」中展开「目标列」，勾选「图书」「运动」和「数码」。三列都不会参与填补、编码或缩放。多次处理特征时，在第一块拼图改目标列。
3. 在「训练模型」选择「分类」下的「多标签分类」。可以选逻辑回归、决策树、极端随机树、随机森林或极端随机树集成。逻辑回归逐个标签训练，四个树模型联合训练。预测时沿用模型的默认判定规则。
4. 在「评估模型」保留「自动判断」。整行准确率只统计全部标签都猜对的行，汉明损失表示所有标签中猜错的比例。微平均 F1 汇总所有标签的统计量再计算，宏平均 F1 则取各标签 F1 的平均值。只看图书时，改选「分类」，指定 `实际_图书` 和 `预测_图书`。

如果把原表直接接到「训练模型」，在这里一次选好目标列即可。例如，下面是训练拼图的 `params`。

```json
{
  "task": "multilabel",
  "target": ["图书", "运动", "数码"],
  "algorithm": "RandomForestClassifier"
}
```

预测新数据时，只需提供训练时使用的特征。每个标签会输出两列，例如 `预测_图书` 和 `概率_图书`。不同标签的概率之和可以大于 1。验证表还会列出每个标签的实际值。

### 多目标回归

一栋楼有供暖和制冷两项能耗。想用同一组建筑特征同时预测这两个数值，可以打开[多目标回归示例](../examples/multioutput-regression.gml.json)。示例用 200 行模拟数据演示操作。

1. 在「划分数据」选择验证方式。示例将目标列留空，随机留出 40 行验证。
2. 在第一块「处理特征」中展开「目标列」，勾选「供暖能耗」和「制冷能耗」。两列都不会作为特征。
3. 在「训练模型」选择「回归」下的「多目标回归」。从「定义模型」接入岭回归，也可以在训练拼图里直接选择算法。修改岭回归的 `alpha` 时，在模型参数里设置。
4. 查看「预测表」。每行按原行号保留两个目标的实际值和预测值。预测新数据时只需提供特征列。

如果直接把原表接到「训练模型」，可以在这里选多个目标列。下面是对应的 `params`。

```json
{
  "task": "multioutput",
  "target": ["供暖能耗", "制冷能耗"],
  "algorithm": "Ridge",
  "kwargs": { "alpha": 1.0 }
}
```

「评估模型」保留「自动判断」时，先分别计算每个目标的 RMSE、MAE 和 R²，再对各目标的同一指标取算术平均。例如，两个目标的 RMSE 分别是 12 和 14，平均 RMSE 就是 13。各目标单位不同或数值相差很大时，建议分列查看误差。某个目标的实际值恒定时，该目标和整体的 R² 都留空。

如果希望两个目标共用一组重要特征，可以搜索「多任务套索回归」（`MultiTaskLasso`）或「多任务弹性网络回归」（`MultiTaskElasticNet`）。这两种模型及其交叉验证版本只接收多个数值目标。名称带 `CV` 的版本会在训练集内部选择正则化强度，外部验证方式仍由「划分数据」决定。

只想评估供暖能耗时，在「评估模型」改选「回归」，选择 `实际_供暖能耗` 和 `预测_供暖能耗`。

### 时间序列预测

[门店示例](../examples/time-series-forecasting.gml.json)用[模拟销量](../examples/store-sales.csv)预测两家门店下周每天能卖多少件商品。在空白工作流中导入 JSON 并应用到画布，选中数据源，点击「选择本机文件」并选择 CSV。点击「全部运行」。

- 下方用 28 天的全部记录预测未来 7 天。查看「选列与改名」，两家店共 14 行。6 月 29 日是周一，东店沿用上周一的销量 45 件。
- 上方在「划分数据」中选择 3 折时间滚动窗口，每折用过去一周预测下一周。「评估模型」按 42 条记录计算平均绝对误差（MAE）、均方根误差（RMSE）和决定系数（R²）。点击各折查看得分。

**设置任务。** 在「训练模型」中选择「时间序列预测」。指定时间列 `time_column` 和数值目标列 `target`，用 `horizon` 设置每条序列向前预测的步数。多条序列还要指定 `series_column`，例如门店编号。自动判断仍只区分表格分类和回归。

**准备历史。** 时间列支持整数、日期、日期时间和 `YYYY-MM-DD` 格式的文本。每条序列至少两行，相邻时间间隔须相同。各组可以交错排列。序列标识使用文本或整数。时间、标识、目标都不能缺失。每步输出一个预测值。

| 模型 | 如何预测 |
|---|---|
| 末值预测（`NaiveForecaster`） | 每一步都使用最后一次观测值 |
| 季节朴素预测（`SeasonalNaiveForecaster`） | 重复最后一个周期。模型参数 `kwargs.period` 默认为 7，每条序列至少要有一个完整周期 |
| 漂移预测（`DriftForecaster`） | 用首尾观测值算出每步的平均变化量，从最后一个值开始外推 |

**查看预测区间。** 在「模型参数」中把「预测区间」设为 80%、90% 或 95%。接入「定义模型」时，在上游设置。以 `"kwargs": {"interval": "90%"}` 为例，预测表保留「预测值」，增加「预测下限_90%」和「预测上限_90%」。默认「不指定」只输出点预测。评估仍使用原来的预测值。

每条序列只用当前训练窗口估计误差。末值预测至少需要 2 条记录，漂移预测需要 3 条，季节朴素预测需要一个周期再加 1 条。门店示例的每折只有 7 天历史，若要试用区间，可以把周期长度改为 3，或在「定义模型」中选择末值预测。

区间采用[基准预测方法的正态近似](https://otexts.com/fpp3/toolbox.html)，假设误差近似正态且互不相关。使用协变量时，按扣除协变量影响后的历史估计误差，将未来协变量值和已拟合的系数视为已知。90% 是每个预测步的目标覆盖率，实际覆盖率可能不同，也不保证整段未来都落在区间内。

**使用已知协变量。** 假设门店下周的促销安排已经确定，在历史表和未来表中都加一列「促销」，用 1 表示促销，0 表示正常营业。将「已知协变量列」设为「促销」（`covariate_column`），把未来表接到「验证数据」，或将训练好的模型和未来表接到「预测新数据」。只用历史表可以训练，生成预测时必须提供未来各步的安排。请只选预测时已经知道的值，避免把事后才知道的信息带入回测。

目前可选一列无缺失的有限数值。每家门店单独用训练期的数据估计线性关系，扣除协变量的影响后执行所选算法，最后按未来的协变量值加回。若某家店历史上从未改变促销状态，就沿用原算法的结果。留空时不使用协变量。

**选择验证方法。** 「划分数据」决定如何切分。示例按日期交错排列两家店的记录，窗口按行移动，每 14 行覆盖两家店的 7 天。也可以直接把历史表和验证表接到「训练模型」。每条参与验证的序列都须从历史末尾的下一步开始，连续且不超过预测步数。随机划分如果打乱了时间或造成缺口，训练或验证时会提示检查数据。模型使用原始时间和销量，接入「处理特征」时也从原表读取这些列。

**复用模型。** 未选协变量且只有历史表时，`fit.predictions` 直接给出各组未来的时间和预测值。接入带目标列的验证表后，结果才有实际值，可用于评估。从对象栏拖出完整历史训练的模型，接到「预测新数据」，提供未来时间、对应的门店和已选的协变量。新表只需包含要预测的已知门店，时间范围遵守相同限制。

### 为组合模型选择基础模型

例如，想让逻辑回归和随机森林一起判断邮件类别，可以选择「投票分类」（`VotingClassifier`）。把 `base_model` 设为 `LogisticRegression`，把 `second_model` 设为 `RandomForestClassifier`。默认按类别投票。要平均两者给出的概率并输出各类别的概率列，把 `voting` 改为 `soft`。

- 分类的基础模型可以选逻辑回归、决策树或随机森林，默认使用逻辑回归。回归可以选岭回归、决策树或随机森林，默认使用岭回归。投票和堆叠的第二个基础模型默认使用决策树。
- 「固定阈值分类」和「调优阈值分类」只支持二分类。前者可以指定判定阈值 `threshold`，后者在训练集内部交叉验证选择阈值。
- 多分类可以选择「一对一分类」「一对其余分类」或「纠错输出码分类」。一对其余分类也能逐个预测多个标签。
- 多标签分类和多目标回归可以逐列独立训练，也可以选「分类器链」或「回归器链」，让后续模型使用前面目标的预测。分类器链要求每折训练的每个标签列都同时包含 0 和 1。

### 对输入数据有要求的算法

打开「算法」时，搜索结果会列出以下模型对输入的要求。训练时会检查实际输入，逐折验证时每一折都要满足这些要求。

| 算法 | 搜索词 | 数据要求 |
|---|---|---|
| 类别朴素贝叶斯 | `CategoricalNB` | 处理后的特征须为非负整数。类别从 0 开始连续编号。预测时不能超过训练时已知的编号范围，可用 `min_categories` 预留类别 |
| 保序回归 | `IsotonicRegression` | 处理后只保留一列特征。超出训练范围时默认使用最近端点的值 |
| 典型相关分析、典型偏最小二乘回归 | `CCA`、`PLSCanonical` | 成分数默认是 1。多目标回归可以调大，上限为训练行数、特征数和目标列数中的最小值 |
| 半径近邻分类、回归 | `RadiusNeighborsClassifier`、`RadiusNeighborsRegressor` | 预测点的半径范围内要有训练样本。找不到邻居时可调大 `radius`，分类也可设置 `outlier_label` |
| 标签传播、标签扩散、自训练分类 | `LabelPropagation`、`LabelSpreading`、`SelfTrainingClassifier` | 用数字 -1 表示未标注的行。每折训练集至少包含两个已标注类别。验证时只保留已标注行。要为所有行生成预测，请用「预测新数据」 |
| 多项式朴素贝叶斯 | `MultinomialNB`、`mnb` | 训练和预测时，处理后的特征都不能有负数 |
| 补集朴素贝叶斯 | `ComplementNB`、`cnb` | 训练和预测时，处理后的特征都不能有负数 |
| 泊松回归 | `PoissonRegressor` | 训练目标不能有负数，且至少有一个正数 |
| 伽马回归 | `GammaRegressor` | 所有训练目标都要大于 0 |
| 正交匹配追踪 | `OrthogonalMatchingPursuit` | 用于多目标回归时，处理后至少需要两列特征 |
| 偏最小二乘回归 | `PLSRegression` | 成分数 `n_components` 不能超过训练行数和处理后的特征数。只有一列特征时可设为 1 |

例如，用词频表判断邮件类别时，可将表格先接到「处理特征」，将「标准化方法」设为「无」，再将处理后的特征接到「训练模型」，选择「多项式朴素贝叶斯」。Z-score 可能把原本非负的词频变成负数。使用 Min-Max 时，新样本中小于训练集最小值的数，缩放后也可能变成负数。

预测门店每天的销量时，目标列中可以有零销量的日期，适合尝试泊松回归。若某一折训练集的销量全部为零，运行会提示检查目标列。GML 会保留你指定的特征处理规则和划分方式。

## 预测验证集或另一张表

训练模型有两个出口。`run(graph, target="fit.fitted")` 只取独立模型，`run(graph, target="fit.predictions")` 只取预测表。需要同时查看两者时，运行到 `fit`，从同一次训练的 `result` 中读取 `result.fitted` 和 `result.predictions`。

独立模型保留估计器和学到的预处理规则。释放训练结果和其他引用后，原表、训练切片和预测表可以单独回收。使用 `prep.rules` 可单独取出预处理器。

| 目的 | 拼图 | 接线 |
|---|---|---|
| 核对留出的 30 行 | 预测验证集 `table.Predict@1` | `data` 接 `fit.predictions`，使用「处理特征」的第二张表 |
| 预测另一份数据 | 预测新数据 `table.Infer@1` | `model` 接 `fit.fitted`，`data` 接任意已有表格或切片 |

新表可以没有目标列，特征列按训练时的列名匹配。下面用原来的特征处理规则预测两个新样本。

```python
import polars as pl
from package.nodes.train.execute import fit_table
from package.nodes.infer.execute import infer_table

history = pl.DataFrame({"数量": [1, 2, 3], "金额": [5, 10, 15]})
model = fit_table(history, target="金额", task="regression")
orders = pl.DataFrame({"编号": ["0003", "0001"], "数量": [6, 4]})
print(infer_table(orders, model, id_column="编号").rows())
```

预测结果按原顺序保留编号，金额分别约为 30 和 20。未指定 `id_column` 时输出原行号。支持 `predict_proba` 的分类器还会输出每个类别的概率。`LinearSVC` 等分类器只输出预测类别。

## 评估模型

在「训练模型」的示例图中增加一块 `{"type": "table.Evaluate@1", "inputs": {"data": "fit.predictions"}}`，命名为 `report`。运行 `run(graph, target="report").metrics` 即可查看整体指标。

也可以直接评估自己已有的表格，指定哪一列是实际值、哪一列是预测值。

```python
import polars as pl
from package.nodes.evaluate.execute import evaluate_table

scores = pl.DataFrame({"真实": [0, 0, 1, 1], "预测": [0, 0, 1, 0], "折号": [1, 1, 1, 2]})
report = evaluate_table(scores, actual="真实", predicted="预测", task="classification")
print(report.metrics["accuracy"])
print(report.folds["accuracy"].to_list())
```

四行中有三行预测正确，整体准确率为 0.75。两折分别有 3 行和 1 行，各自准确率为 1 和 0。整体指标按所有行一起计算。分类还提供宏平均精确率、召回率和 F1。回归提供 MAE、RMSE 和 R²，实际值恒定时 R² 留空。

## 计算特征重要性

在「评估」中添加「计算特征重要性」，把「训练模型」的「训练好的模型」出口接到它的模型入口。两种方法回答的问题不同。

- **模型内置**。模型给哪些输入特征分配了较大的权重？线性模型按系数绝对值排序，多分类取各类别的平均绝对系数。特征的单位会影响系数大小。树模型直接读取各个特征带来的不纯度下降，取值较多的特征可能排得较高。
- **置换重要性**。打乱某一列后，模型在验证表上的表现变差多少？请把「划分数据」的第二张切片接到验证表入口，保留目标列和原始输入列。GML 每次只打乱一列，复用训练时的预处理规则和模型。比如「城市」编码成多列后，仍只打乱原始的「城市」列，结果也只有一行「城市」。

举例来说，可以在同一份鸢尾花数据上比较两种方法。

```python
from package.runtime import steps as ml

source = ml.sklearn_dataset(dataset="load_iris")
split = ml.split_table(source, target="target")
fit = ml.fit_table(split.first, algorithm="tree")
weights = ml.feature_importance(fit.fitted)
changes = ml.feature_importance(
    fit.fitted, split.second, method="permutation", metric="accuracy", repeats=5, seed=42
)
```

分类可用准确率或宏平均 F1，回归可用 RMSE、MAE 或 R²。准确率、F1 和 R² 取下降量，RMSE 和 MAE 取增加量。假如准确率从 90% 降到 80%，模型预览显示下降 10 个百分点，拼图输出表中保存 0.1。表中还会保留基准值和多次置换的标准差。

分数越高，说明这个模型在这份验证表上越依赖该列。负值表示打乱后表现反而变好。两列信息相近时，其中一列可能代替另一列。请结合验证集大小和标准差解读排名，不能据此判断因果关系。

## 逐折训练和评分

用「划分数据」选择 K 折或时间滚动窗口。把同一次划分的 `first` 和 `second` 分别接到「处理特征」的 `data` 和 `other`。读取预测表时，GML 会复用当前折的模型，其他折分别重新拟合特征处理规则和模型。每行预测都来自没用这一行训练过的模型。

```python
from package.runtime.engine import run

graph = {
    "schemaVersion": 1,
    "nodes": {
        "source": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
        "cut": {"type": "table.Split@1", "inputs": {"data": "source"},
                "params": {"target": "target", "method": "kfold", "folds": 5}},
        "prep": {"type": "table.Prepare@1", "inputs": {"data": "cut.first", "other": "cut.second"}},
        "fit": {"type": "table.Fit@1", "inputs": {"data": "prep"}},
        "report": {"type": "table.Evaluate@1", "inputs": {"data": "fit.predictions"}},
    },
}
result = run(graph, target="report")
print(result.metrics)
print(result.folds["行数"].to_list())
```

示例得到 5 折，每折 30 行，整体指标覆盖 150 行。时间滚动窗口只汇总实际参与验证的行。预测表按原行号排序，附有折号。只取 `fit.fitted` 时返回当前折训练的模型，预测新数据时也使用这个模型。

使用表格输入时，只接一张训练表且没有单独的验证表时，读取 `fit.predictions` 会在这张表内部做折外预测，默认分 5 折。可在「训练模型」中设置 `oof_folds`。若要让最终模型用到全部样本，请把完整训练表接到「训练模型」或「处理特征」，再取 `fit.fitted`。

## 合并列

「合并列」将两张或更多表横向拼接。把上游出口依次写进 `inputs.tables`。增加一个出口，就多合并一张表。各表可以有不同数量的列。

下面用鸢尾花的三组折外预测训练第四个模型。需要先安装 `.[sklearn]`。

```python
from package.runtime.engine import run

nodes = {"iris": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}}}
for name in ("linear", "tree", "forest"):
    nodes[name] = {
        "type": "table.Fit@1",
        "inputs": {"data": "iris"},
        "params": {"algorithm": name},
    }
nodes["merge"] = {
    "type": "table.Merge@1",
    "inputs": {"tables": ["linear.predictions", "tree.predictions", "forest.predictions"]},
}
nodes["fourth"] = {
    "type": "table.Fit@1",
    "inputs": {"data": "merge"},
    "params": {"target": "实际值", "exclude": "原行号,折号"},
}
model = run({"schemaVersion": 1, "nodes": nodes}, target="fourth")
print(model.prepared.train.shape)
```

第四个模型使用 150 行、12 列特征。每个模型贡献 1 列预测类别和 3 列概率。各表一致的原行号、实际值和折号只保留一份，同名预测列按输入顺序追加 ` (2)`、` (3)`。这里演示如何训练，评估整个组合时请另留一份所有模型都没有见过的数据。

| `align` | 对齐方式 |
|---|---|
| `auto`（默认） | 行数相同，按第一张表的原行号匹配。没有原行号的表从 1 开始编号。 |
| `inner` | 只保留各表共有的原行号，顺序与第一张表一致。 |
| `position` | 行数相同，按当前位置拼接。原行号不一致时，预览会提示核对。 |

## 导出文件

把表格或预测表接到「导出文件」。导出包含所有行，预览页数不影响文件内容。运行时用 `output_directory` 指定已有的输出目录。工作流只保存文件名，不会覆盖同名文件。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from package.runtime.engine import run

graph = {"schemaVersion": 1, "nodes": {
    "iris": {"type": "dataset.Sklearn@1", "params": {"dataset": "load_iris"}},
    "save": {"type": "table.Export@1", "inputs": {"data": "iris"},
             "params": {"filename": "鸢尾花.csv"}},
}}
with TemporaryDirectory() as folder:
    table = run(graph, target="save", output_directory=folder)
    print(table.height, (Path(folder) / "鸢尾花.csv").is_file())
```

示例输出 `150 True`，临时目录在示例结束后清理。要保留文件，请把 `output_directory` 换成自己的目录。使用本地文件时，另用 `directory` 指定输入目录。只有运行到导出步骤时才会写文件。

## 导出前核对提交文件

先用「选列与改名」整理预测结果，再把提交模板接到「导出文件」的 `template` 入口。模板只提供表头、行数和可选的编号顺序，不会替换你的预测值。

```python
from tempfile import TemporaryDirectory
import polars as pl
from package.nodes.export.execute import export_table

data = pl.DataFrame({"score": [0.2, 0.8], "id": ["001", "002"]})
template = pl.DataFrame({"id": ["002", "001"], "score": [None, None]})
with TemporaryDirectory() as folder:
    rows = export_table(data, template, filename="submission.csv",
                        id_column="id", probability_columns="score", output_directory=folder)
    print(rows.rows())
```

结果按模板顺序排列，得到 `[('002', 0.8), ('001', 0.2)]`。读取 CSV 时，如果编号有前导零，请在数据和模板两侧都设置 `text_columns="id"`。

- 接入模板、填写编号列或指定概率列，都会启动提交自检。普通导出不做这些检查，可以保留空值。
- 自检会检查空值、空白、NaN 和无穷大。指定 `id_column` 后核对编号唯一性，有模板时还会按编号对齐。留空时保留原行序，请自行确认每行对应的样本。
- 只有 `probability_columns` 指定的列才检查 0 到 1 的范围。可用逗号分隔列名，或在 JSON 中填写列名数组。自检失败时不会生成文件。数据行号从 1 开始，不含表头。

## 分别保存数据、模型和评估结果

在画布上运行后，从结果栏选中要保留的拼图或预测表，再点击对应的保存按钮。默认下载 ZIP，解压后可以用下表中的函数读取。启动时指定 `--output-dir` 可以直接保存到已有目录。

只需要表格文件时，点击「下载 CSV」。当前切片和预览折决定保存范围，翻页不会改变行数。详见[保存结果](canvas.md#保存结果)。

一次训练可以产生多份结果。只想把模型用到新数据时，保存 `result.fitted` 即可。保存模型不会计算预测，也不会单独写出数据表。近邻模型等算法会在模型内部保留训练样本，分享模型前请确认这些数据可以共享。需要检查每一行预测时，单独保存 `result.predictions`。

| 要保留的内容 | 保存函数 | 读取函数 | 目录里的文件 |
|---|---|---|---|
| 原表、切片或预测表 | `save_data` | `load_data` | `data.parquet` |
| 训练好的表格模型 | `save_model` | `load_model` | `model.joblib` 和 `preprocessor.joblib` |
| 训练好的时间序列模型 | `save_model` | `load_model` | `model.joblib`，包含各组时间间隔和预测所需的历史值 |
| 单独的预处理器 | `save_model` | `load_preprocessor` | `preprocessor.joblib` |
| 评估结果 | `save_report` | `load_report` | `metrics.json`，有分折结果时另存 `fold_scores.parquet` |

每次保存都会在指定目录下新建一个文件夹，附上 `metadata.json`，并返回文件夹路径。下例用全部 150 行训练模型，再用 5 折的折外预测评估。示例目录会自动清理。要长期保留结果，请把 `directory` 设为已有的输出目录。

```python
from tempfile import TemporaryDirectory

from package.nodes.evaluate.execute import evaluate_table
from package.nodes.infer.execute import infer_table
from package.nodes.sklearn.execute import sklearn_dataset
from package.nodes.train.execute import fit_table
from package.runtime.artifacts import (
    load_data, load_model, load_report, save_data, save_model, save_report,
)

iris = sklearn_dataset(dataset="load_iris")
result = fit_table(iris)
with TemporaryDirectory() as root:
    model_dir = save_model(result.fitted, directory=root)
    rows = result.predictions
    data_dir = save_data(rows, directory=root)
    report_dir = save_report(evaluate_table(rows), directory=root)

    new = iris.drop("target").head(3)
    print(infer_table(new, load_model(model_dir)).height)
    print(load_data(data_dir).height, load_report(report_dir).folds.height)
```

第一行输出 `3`，第二行输出 `150 5`。只用某一折训练时，保存的是当前折的模型。需要全量模型时，先用完整训练表拟合。单独保存预处理器时，传入 `result.fitted.preprocessor` 或「处理特征」的 `rules` 出口。读取后调用 `.transform(data)` 即可处理新表。

- 数据表保留列名、类型和行序。切片保留目标列和当前行的原始编号，编号单独写入 `row_ids.parquet`。保存切片不会带入其余样本和分折方案。需要提交 CSV 时，请用「导出文件」。
- 加载 joblib 文件可能执行代码。只加载来自可信来源的本地模型和预处理器，并使用相同的依赖版本。模型清单记录了训练行数、特征、目标和依赖版本。
- 当工件清单列出 `predictions.csv` 时，`load_data` 会从 CSV 推断列类型。文本编号可能丢失前导零，例如 `007` 可能读成 `7`。

## 拼图可以连接哪些输入

Python 负责计算和生成端口声明。TypeScript 读取同一份声明，判断画布上的连线是否兼容。例如，「训练模型」的预测表可以接入「合并列」，训练好的模型可以接入「预测新数据」。详见[输入与输出协议](ports.md)。

## 检查一条工作流

下面的示例用两个模型和一块「合并列」演示连线检查。在项目根目录运行 `python`，将下面的代码粘贴到 Python 3.11 解释器。检查工作流只用到标准库。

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

把 `forest.predictions` 改成 `missing.predictions`，再运行一次。提示会指出 `merge.tables[1]`（第 2 条连线）引用的拼图 `missing` 不存在。要在程序中定位出错的拼图和端口，见[友好报错](errors.md)。

工作流检查只读取结构和引用，不会加载数据或执行拼图。拼图能否处理这些输入，由后续的执行引擎判断。
