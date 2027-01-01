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

- `executed` 和 `reused` 分别列出本次实际计算和直接复用的拼图 ID 及按需计算的出口。先训练模型再首次读取预测表时，`fit` 会列在复用记录中，`fit.predictions` 会列在执行记录中。执行器仍会检查目标依赖的连线和参数。
- 改名和移动拼图不影响计算。修改类型、参数或输入引用后，相关拼图和依赖它的下游需要重算。本地文件按文件标识、大小和时间等信息判断是否变化。
- 同一会话会保留生成的数据样本，方便比较不同模型。需要重新采样时调用 `clear()`。每次运行到「导出文件」都执行写入。
- 同一个会话按顺序使用。返回的对象可能供后续拼图复用，请避免原地修改。清空会话会释放它持有的结果，调用方持有的引用仍然有效。

## 按页查看结果

[preview_result](../package/runtime/preview.py) 接收一块拼图或一个出口的实际结果。返回值包含摘要 `summary`、指标 `stats` 和表格列表 `tables`。每张表都有列名、列类型、缺失值数、总行数和当前页的样本。列概况中的 `nulls` 统计整列的空值和浮点 `NaN`。

```python
import polars as pl
from package.runtime.preview import preview_result

table = pl.DataFrame({"编号": ["007", "008", "009"]})
page = preview_result(table, offset=1, limit=1)
print(page["tables"][0]["rows"])
```

`offset` 从 0 开始，`limit` 可设为 1 到 100。上例只返回编号 008，表格本身仍有三行。划分结果的两张切片可以分别查看。查看训练模型时只展示模型摘要和特征名，需要逐行预测时选择 `predictions` 出口。

有缺失明细或填补记录时，表格还会返回 `missing`。表格行和明细分别使用同一组 `offset`、`limit` 分页。表格的 `total` 是总行数，`missing.total` 是缺失单元格数。两者可能不同。查看明细时，请按 `missing.total` 判断是否还有下一页。

`missing.items` 中的 `position` 是从 1 开始的表内行号，`column` 是输入列名，`kind` 区分空值和浮点 `NaN`。如果上游保留了原行号，明细中的 `rowId` 和表格中的 `rowIds` 可用于对照原表。处理特征后，明细中的 `filled` 为缩放或编码前的填充值。保留空值时省略该字段。

特征表的 `before` 包含当前页对应的原始特征列名、行和列索引。输出列通过 `indices` 引用输入列，独热编码的多个输出可共用一份原值。

模型预览的 `model` 包含任务、训练参数、已有评估和可用的 `importanceMethods`。树模型的 `importance` 和线性模型的 `coefficients.values` 按模型输入特征 `columns` 排列。支持置换时，`permutationColumns` 列出原始列，`permutationMetrics` 列出可选指标，`hasValidation` 表示本次运行是否有带目标列的验证表。预览本身不会触发置换。

## 常驻 Python 进程

[LocalKernel](../package/runtime/kernel.py) 在首次计算时启动独立的 Python 进程。服务与内核通过进程间管道传递 JSON，完整表格和模型留在运行环境中，浏览器只接收目录和预览。内核只接受工作流请求，没有执行任意 Python 源码的接口。

| 请求 | 参数 | 行为 |
|---|---|---|
| `run` | `workspace`、`graph`、`target` | 运行到指定拼图或出口，返回 `runId`、执行记录和第一页预览 |
| `run-all` | `workspace`、`graph` | 一次运行所有分支，返回可查看的 `targets` 和最后一块拼图的预览 |
| `save` | `workspace`、`runId`、`target`、`kind` | `data` 需要 `table`，可传入 `fold`。模型、预处理器和评估使用结果返回的 `artifactKind`，不传表格和折号 |
| `download` | `workspace`、`runId`、`target`、`table`、可选的 `fold`、`columns` 和 `metrics` | 默认下载整张表。传入 `columns` 时按给定顺序导出列概览，可用 `metrics` 指定指标。发送 UTF-8 CSV 后清理临时文件 |
| `columns` | `workspace`、`graph`、`target` | 运行到指定表格或特征出口，只返回列名和特征的目标列。保留当前运行的分页结果 |
| `object-preview` | `workspace`、`kind`、`id` | 按对象类型和版本读取已保存的数据或模型，返回独立的 `runId` 和第一页预览 |
| `importance` | `workspace`、`runId`、`target`、`metric`、`repeats`、`seed` 和可选的 `dataId` | 复用当前模型计算置换重要性，返回基准值、逐列变化均值和标准差。省略数据版本时只使用本次验证表 |
| `page` | `workspace`、`runId`、`offset`、可选的 `target` 和 `fold` | 读取最近一次运行或当前预览的对象，每页最多 25 行。折号从 1 开始 |
| `column-stats` | `workspace`、`runId`、`target`、`table`、`columns`、可选的 `fold`、`metrics` 和 `distribution` | 每次统计 1 至 25 列。`distribution` 默认为 `true`，数值分布最多分为 10 个等宽区间 |
| `profile-object` | `workspace`、`runId`、`target`、`table`、`columns`、可选的 `fold` 和 `metrics` | 将所选列的概览保存为数据对象，返回版本 `id` 和更新后的 `objects`。保存和下载都可以跨页选列 |
| `objects` | `workspace` | 返回当前工作区的对象目录，不启动计算进程 |
| `rename-object` | `workspace`、`id`、`name` | 传 `family` 改整组名称，传对象 `id` 改单个版本的名称 |
| `reset` | 空对象 | 停止进程，清空运行缓存和分页结果，保留对象栏。下次运行时启动进程 |

三个工作区 `sklearn`、`local`、`empty` 各有独立会话。每个工作区保留最近一次运行和当前查看的一个对象版本。切换对象只替换对象预览编号，完成下一次运行后，旧的两个编号都失效。翻页不会重复执行工作流。

内核一次处理一个请求。默认计算时限为 300 秒，可在创建内核时设置 `timeout`。超时会停止进程并释放所有会话。通过 Python 直接创建内核时，请在脚本的 `if __name__ == "__main__"` 中使用 `with LocalKernel() as kernel`，离开代码块时自动关闭进程。

## 对象目录与镜像

`run` 和 `run-all` 成功后，响应的 `objects` 列出可引用的对象。每项包含对象标识 `id`、所属系列 `family`、类型 `kind`、名称 `name`、版本号 `version`、来源拼图 `source` 和原始出口 `output`。数据表还提供行数和列数。模型另有算法名 `algorithm` 和自定义标志 `custom`。同一系列按成功生成的结果从 1 开始编号。

[对象目录](../package/runtime/objects.py)按工作区分开存储。每次运行把新增的对象一起写入 SQLite，表格保留原行号和分折信息，模型保存独立预测器、预处理规则和训练参数。快照会占用本机磁盘空间，临时模式在停止服务后清理快照。对象载入只接受当前目录中已登记的 ID，不接受文件路径或外部序列化内容。

两类镜像分别使用 `object.Data@1` 和 `object.Model@1`，参数 `object_id` 指向固定对象。镜像没有输入，只有数据表或模型出口。执行前先检查当前目标依赖的镜像。任何一个引用缺失时都停止本次运行。执行器不会沿来源记录回到原训练步骤。

## 启动本机服务

按 [安装说明](../README.md) 配置 Python 环境。在仓库根目录构建画布，然后启动服务。

```sh
npm --prefix package/frontend ci --ignore-scripts
npm --prefix package/frontend run build
python -m package.runtime --port 8769
```

打开终端打印的本机地址。用 Ctrl+C 停止服务。端口占用时可以用 `--port 0` 自动选择端口。临时模式下，浏览器按地址保存工作流草稿，想继续编辑时请使用相同的端口。

- 默认情况下，选中的 CSV、TSV、Parquet 和 JSONL 文件会复制到本机临时目录。每个文件最多 128 MB。同名文件独立存放。重启内核会保留文件，停止服务会删除临时副本。
- 需要直接读取已有文件时，启动时加上 `--data-dir 数据目录`，在拼图中填写该目录下的文件名。此时不接受上传。
- 要运行「导出文件」，启动时加上 `--output-dir 导出目录`。数据目录和导出目录都需要提前创建。用 `--timeout 秒数` 调整计算时限。
- 使用自定义拼图时，启动前把审查过的 Python 文件放入单独的目录，启动时指定 `--pieces-dir 拼图目录`。省略此参数时可通过 `GML_PIECES_DIR` 指定。加载目录和[执行自定义代码](custom-pieces.md)使用当前用户权限。

服务只监听 `127.0.0.1`。画布用 POST 请求访问 `/api/请求名`，例如 `/api/run`、`/api/run-all` 和 `/api/page`，请求体为上表中的 JSON 对象，最大 1 MB。`/api/file` 接收二进制内容，文件名经 URL 编码后放入 `X-GML-File`，响应中的 `file` 用作读表参数。服务检查请求的来源地址和页面提供的 `X-GML-Token`。请只在本机使用，并只运行可信的工作流。

## 保存项目

先创建一个文件夹，再运行 `python -m package.runtime --project-dir "花种识别" --open`。Windows 用户也可将文件夹拖到 `script/start.bat` 上。Python 调用方使用 `create_server(project_directory=目录)`。项目路径只能在启动时指定。请只打开可信的项目，同一时间只用一个服务打开同一项目。

| 项目文件夹内的位置 | 保存内容 |
|---|---|
| `.gml/drafts.sqlite` | 每个工作区最后一次保存的画布，包含组合、连线、位置和镜像引用 |
| `.gml/uploads/` | 上传的表格副本。使用 `--data-dir` 时仍从指定目录读取，不会复制到项目内 |
| `.gml/objects/` | 每个工作区的数据对象、模型、版本号、来源和名称 |
| `.gml/project.id` | 项目标识。服务打开期间锁定此文件 |

重新打开项目后，工作台会恢复保存的画布，不会自动运行，也不会恢复撤销记录、计算缓存、结果预览或未应用的代码。通过 `--data-dir`、`--output-dir` 或 `--pieces-dir` 指定的外部目录仍需在启动时提供。项目与浏览器草稿分开保存。要复用临时模式的工作流，可先导出 JSON，在项目中导入，再重新选择文件和生成所需的对象。

工作台按当前用户、项目标识和工作区验证对象内容，再检查 Python 主次版本和 Polars 版本。模型还需使用保存时的 scikit-learn 版本。请妥善保管用户主目录下的 `.gml-user/objects.key`，不要随项目分发。更换用户、丢失密钥或环境不兼容时，旧版本仍会列出，但无法直接使用。可以恢复原环境，或重新运行来源拼图并手动切换镜像。

停止服务后可备份整个 `.gml`。文件中可能含有原始数据和训练结果，签名不会加密内容。版本和上传的表格会持续占用磁盘，删除镜像不会释放这些文件。

### 找回其他工作区的草稿

直接打开本机地址时，工作台默认恢复 `sklearn` 工作区。只安装基础依赖时，工作台会打开 `local` 工作区。要打开 `sklearn` 工作区，请先安装 sklearn 依赖。示例只在没有保存过画布时出现。

如果曾在其他起点保存过草稿，可以打开对应的链接，或在本机地址末尾加上以下参数。临时模式需要使用保存时的浏览器和地址，项目模式需要打开同一个项目文件夹。

| 保存草稿时的起点 | 地址参数 |
|---|---|
| sklearn 内置数据集 | `?template=sklearn` |
| 本地表格 | `?template=local` |
| 空白工作流 | `?template=empty` |

要在默认画布继续编辑，点击「导出」，选择「工作流（JSON）」。打开不带参数的本机地址，点击「导入工作流」，选择刚下载的 JSON。原工作区的草稿和对象仍会保留。JSON 只包含镜像的对象 ID，无法把对象版本带到另一个工作区。要继续使用这些版本，请打开对应的工作区链接。

### 项目草稿接口

画布用 `POST /api/project/load` 提交 `workspace`，取回 `graph` 和修订号 `revision`。新画布返回 `null` 和 0。每次通过 `POST /api/project/save` 发送 `workspace`、`graph` 和上次收到的 `revision`，保存成功后返回新的修订号。其他标签页已保存更新时，服务返回 HTTP 409。请先导出当前 JSON 保留修改，再刷新查看新版。

## 导出运行包

向 `/api/bundle` 提交只含 `graph` 的 JSON 对象。服务先检查连线和参数，返回 [ZIP 运行包](bundle.md)。打包无需启动内核，也不会执行拼图或写入导出目录。压缩包包含工作流参数、注释和引用的自定义拼图源码，分享前请检查这些内容。

## 转换 Python 草稿

以下接口接受同一页面的 POST 请求。它们只转换[受支持的拼图调用](python.md)，不执行提交的脚本，也不会启动或重置内核。

| 请求 | 请求体字段 | 响应字段 |
|---|---|---|
| `/api/python/generate` | `graph` 工作流 | `source` 脚本文本 |
| `/api/python/parse` | `source` 脚本文本，可选的 `base` 原工作流 | `graph` 工作流 |

导入失败时，查看 `error.message`。能定位到语句的错误会在 `error.details.line` 中返回从 1 开始的行号。
