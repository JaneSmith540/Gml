![GML 木纹拼图与横版标志](docs/brand/gml-banner.png)

# GML · Graphical Machine Learning

**面向机器学习的可视化编程环境**

GML 用拼图表示读取数据、处理特征、训练和预测等步骤。连线表示数据从哪块拼图流到哪块拼图。工作流保存为 JSON，方便查看和修改。

在画布中选中拼图，点击「运行至此」查看数据。Python 内核会复用已经算好的上游结果。

## 打开工作流画布

准备 Python 3.11 虚拟环境和 Node.js 24。在项目根目录激活虚拟环境，再运行以下命令。

```sh
python -m pip install -e ".[sklearn]"
npm --prefix package/frontend ci --ignore-scripts
npm --prefix package/frontend run build
python -m package.runtime
```

打开终端打印的本机地址。左上角可以选择「sklearn 内置数据集」「本地表格」或「空白工作流」。三个起点分别保存草稿。刷新时请使用相同的浏览器和地址。只安装基础依赖时，可从本地表格或空白工作流开始。

1. 选择「sklearn 内置数据集」，点击「鸢尾花」和「运行至此」，在下方查看 150 行数据。用右侧的翻页按钮查看更多行。
2. 点击「划分数据」，运行后在结果面板切换两张切片。选中「训练模型」，在「运行至此」旁选择「预测表」再运行。选中「评估模型」运行，查看准确率等指标。
3. 试用自己的数据时，切换到「本地表格」，点击「选择本机文件」。文件只复制到本机服务，停止服务后需要重新选择。要直接读取已有目录或导出文件，见[本机服务参数](docs/runtime.md#启动本机服务)。

在「添加拼图」中点击「自定义拼图」，可以设置输入、输出和参数，编写 Python 函数并下载源码。请检查文件后再放入可信目录，具体步骤见[自定义拼图](docs/custom-pieces.md)。

要在其他电脑上运行，请先应用 Python 或 JSON 草稿，再点击「导出运行包」。ZIP 包含工作流、用到的自定义拼图源码和运行环境所需的代码。请按[运行包说明](docs/bundle.md)安装依赖，并自行提供本地数据。训练好的模型需要单独保存。

点击拼图查看端口和参数。可以拖动端口接线，也可以在右侧选择输入拼图。按住 Ctrl 或 Command 点击多块拼图，按 Delete 删除，按 Ctrl+Z 或 Command+Z 撤销。选择一条连线后可以单独断开它。

选中一组拼图，按 Ctrl+C 复制或 Ctrl+X 剪切，到另一张画布按 Ctrl+V 粘贴。不同本机端口也可以互相粘贴。只想在当前画布上多放一组时，按 Ctrl+D 创建副本。详见[画布快捷键](docs/canvas.md#选择和撤销)。

右键点击拼图可以重命名、复制或删除。右键点击画布空白处可以添加或粘贴拼图。右键点击连线可断开连接。

点击右上角「JSON」可以编辑工作流或导入文件。选择「应用到画布」同步拼图和连线。选择「导出 JSON」下载当前编辑器里的草稿，文件名为 `workflow.gml.json`。草稿只保存配置，不包含数据文件或模型。详见[画布开发与验证](docs/canvas.md)。

### 在画布和 Python 之间切换

打开「sklearn 内置数据集」，点击右上角「Python」。把 `load_iris` 改为 `load_wine`，按 Ctrl+Enter 应用到画布。选中数据源，点击「运行至此」，预览会显示 178 行葡萄酒数据。按 Ctrl+Z 可以撤销这次编辑。

「导入 Python」读取 `.py` 文件，「导出 Python」保存 `workflow.py`。编辑器只识别[支持的 GML 拼图调用](docs/python.md)，应用时不会运行脚本。需要完整保留画布布局和自定义名称时，请导出 JSON。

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

结果是 `[['0007', 12], ['NA', 8]]`。读取自己的数据时，给 `directory` 传入数据目录，给 `file` 传入单个文件名。支持带表头的 UTF-8 CSV、TSV，以及 Parquet 和 JSONL。只有 CSV 和 TSV 支持用 `text_columns` 指定文本列，列名之间用逗号分隔。

`preview` 默认返回前 25 行。用 `offset` 指定跳过的行数，`limit` 指定每页 1 到 100 行。统计值覆盖整张表，预览不会截断下游要用的原始数据。

## 查看列概览

将原表接到 `table.Profile@1` 的 `data` 入口。每个字段占一行，可以继续选列或查看某一页。

```python
import polars as pl
from package.nodes.profile.execute import profile_table

data = pl.DataFrame({"城市": ["杭州", "成都", "杭州"], "分数": [10.0, None, 30.0]})
print(profile_table(data).select("列名", "空值数", "唯一值数", "平均值").rows())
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

在 Python 脚本里可以[直接调用拼图函数](docs/python.md)。需要按工作流中的连线执行时，使用下面的 `run` 接口。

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

时间序列使用 `method="time_rolling_window"`。请事先按时间从早到晚排列，拼图按输入行序移动窗口。假设有 11 行，分成 3 折。

| 折号 | 切片一（历史行） | 切片二（后续行） |
|---|---|---|
| 1 | 1–5 | 6–7 |
| 2 | 3–7 | 8–9 |
| 3 | 5–9 | 10–11 |

两张切片的长度各自保持不变。最早的 5 行只用于历史窗口，不进入切片二。

## 处理特征

给「处理特征」接一张表，即可填补缺失值、编码类别并缩放数值。做验证时，把 `cut.first` 接到 `data`，`cut.second` 接到 `other`。填补值、类别列表和缩放范围都从第一张表学习。第二张表不参与拟合。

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

「训练模型」只接收一张表或一份处理后的特征。下面的工作流用第一张切片训练决策树，第二张切片只按训练时学到的规则处理。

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

输出为 `DecisionTreeClassifier (120, 4)`。`algorithm` 可选 `tree`（决策树）、`forest`（随机森林）或 `linear`（分类用逻辑回归，回归用线性回归）。在 `kwargs` 中可以填写对应 sklearn 模型的参数，例如随机森林的 `n_estimators`。同名设置以 `kwargs` 为准。

直接接入原表时，在训练拼图指定 `target`，通过 `exclude` 忽略编号等列。接入「处理特征」时，在处理特征之前选好目标和要忽略的列。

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

预测结果按原顺序保留编号，金额分别约为 30 和 20。未指定 `id_column` 时输出原行号。分类任务还会输出每个类别的概率。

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

只接一张训练表且没有单独的验证表时，读取 `fit.predictions` 会在这张表内部做折外预测，默认分 5 折。可在「训练模型」中设置 `oof_folds`。若要让最终模型用到全部样本，请把完整训练表接到「训练模型」或「处理特征」，再取 `fit.fitted`。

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

只需要表格文件时，点击「下载 CSV」。当前切片和预览折决定保存范围，翻页不会改变行数。详见[保存结果](docs/canvas.md#保存结果)。

一次训练可以产生多份结果。只想把模型用到新数据时，保存 `result.fitted` 即可。保存模型不会计算预测，也不会写出数据表。需要检查每一行预测时，单独保存 `result.predictions`。

| 要保留的内容 | 保存函数 | 读取函数 | 目录里的文件 |
|---|---|---|---|
| 原表、切片或预测表 | `save_data` | `load_data` | `data.parquet` |
| 训练好的模型 | `save_model` | `load_model` | `model.joblib` 和 `preprocessor.joblib` |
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

Python 负责计算和生成端口声明。TypeScript 读取同一份声明，判断画布上的连线是否兼容。例如，「训练模型」的预测表可以接入「合并列」，训练好的模型可以接入「预测新数据」。详见[输入与输出协议](docs/ports.md)。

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

把 `forest.predictions` 改成 `missing.predictions`，再运行一次。提示会指出 `merge.tables[1]`（第 2 条连线）引用的拼图 `missing` 不存在。要在程序中定位出错的拼图和端口，见[友好报错](docs/errors.md)。

工作流检查只读取结构和引用，不会加载数据或执行拼图。拼图能否处理这些输入，由后续的执行引擎判断。

## 运行测试

```sh
python -B -m unittest discover -v
```

检查逻辑见[工作流协议](package/shared/protocol/workflow.py)，输入和错误示例见[单元测试](package/shared/protocol/test_workflow.py)。

## 许可证

[Apache License 2.0](LICENSE)
