# 画布开发与验证

按[启动说明](../README.md#打开工作流画布)安装依赖。[前端目录](../package/frontend/)使用 React、TypeScript、React Flow 和 Vite。

## 从拼图目录到连线

1. Vite 启动或构建时运行 `python -m package.nodes.editor`。需要指定解释器时，把 `GML_PYTHON` 设为该解释器的绝对路径。安装或修改拼图后重新启动开发服务。
2. [工作流编辑函数](../package/frontend/workflow.ts)用[端口声明](ports.md)校验草稿。[画布](../package/frontend/Board.tsx)把输入引用画成连线。移动拼图更新 `layout`，接线更新 `inputs`。
3. [详情面板](../package/frontend/Inspector.tsx)列出类型匹配的上游出口。[参数表单](../package/frontend/Parameters.tsx)按拼图声明生成控件。改动在失去焦点或选择选项时应用，填写有误的值保留在输入框内。
4. [工作台](../package/frontend/App.tsx)用浏览器本地存储保存已应用的工作流。每个起点有独立草稿，刷新后恢复拼图、参数、连线和位置。撤销记录只保留在本次编辑中。

## 选择和撤销

- 按住 Ctrl 或 Command 依次点击拼图，再点一次可以取消选中。按 Ctrl+A 或 Command+A 全选。按 Esc 清空选区。
- 拖动选中的拼图可一起移动。按 Delete 删除选中的拼图和相连的线。
- 按 Ctrl+Z 撤销一次编辑，同时恢复这一组拼图的选中状态。Ctrl+Shift+Z 或 Ctrl+Y 重做。macOS 可以用 Command 替代 Ctrl。
- 选择拼图不占用撤销次数。在输入框中编辑时，快捷键交给输入框处理。

## 创建副本

选中一块或多块拼图后，点击工具栏的「创建副本」，或按 Ctrl+D（macOS 用 Command+D）。副本会在附近的空位出现并自动选中。此操作不占用剪贴板。

副本保留拼图参数、组内连线和相对位置。只选中「划分数据」和「处理特征」时，两张切片会接到副本中对应的入口。数据源在选区外，需要重新连接。运行结果和模型对象留在内核中。

## 跨画布复制

1. 在「本地表格」中选中数据源，按住 Ctrl 点击「查看列概览」，按 Ctrl+C。
2. 切换到「sklearn 内置数据集」或另一端口的 GML 页面。点击画布空白处，按 Ctrl+V。新粘贴的两块拼图会一起选中，列概览连接的是刚粘贴的数据源。
3. 使用 Ctrl+X 可剪切选区。剪切和粘贴分别记为一次编辑，两张画布各自撤销。

剪贴板存放工作流 JSON，包含参数和文件名。它只复制选区内部的连线，不传递数据文件、模型或运行结果。跨服务使用本机文件时，请核对目标目录或重新选择文件。粘贴前会检查拼图类型、连线和大小，失败时画布保持不变。

## 右键菜单

| 右键位置 | 可以执行的操作 |
|---|---|
| 单块拼图 | 运行至此、重命名、复制、剪切、创建副本、删除 |
| 选中的一组拼图 | 复制、剪切、创建副本、删除整组 |
| 画布空白处 | 在点击处添加拼图、粘贴、全选、撤销、重做 |
| 连线 | 断开这条连线 |

右键点击选区外的拼图会单独选中它。按上下方向键选择命令，按 Enter 确认，按 Esc 关闭菜单。运行命令只在本机服务可用且内核空闲时出现。

浏览器可能要求授权菜单访问剪贴板。无法写入时，剪切会保留原选区。也可以关闭菜单，直接使用复制、剪切和粘贴快捷键。

## 运行与查看结果

按[本机服务说明](runtime.md#启动本机服务)启动画布和 Python 内核。只开发前端时，运行 `npm --prefix package/frontend run dev` 可以编辑工作流。Vite 开发服务不提供计算和文件上传。工作流包含文件名和参数，请勿在参数中填写密钥。

1. 选中一块拼图，点击「运行至此」。多出口拼图可以在按钮旁选择要看的结果。例如，「训练模型」的「拼图概览」展示模型和特征，「预测表」展示每一行预测。
2. 在[结果面板](../package/frontend/ResultPanel.tsx)翻页、切换切片或放大表格。点击「执行 · 复用」查看本次计算记录。改动参数或连线会收起结果，请再次运行。移动和改名不影响正在查看的结果。
3. 刷新恢复草稿，不会自动运行。浏览器通过[运行接口](../package/frontend/runtime.ts)向同一地址发送请求。每个起点只保留最近一次运行供翻页。同一起点的其他标签页再次运行时，请重新运行当前拼图以查看结果。
4. 「重启内核」会释放所有起点的计算结果。画布和临时文件会保留。停止本机服务后，临时文件也会删除。使用 `--data-dir` 时，直接输入文件名即可。

## 在画布、Python 和 JSON 之间切换

[草稿编辑器](../package/frontend/WorkflowPanel.tsx) 提供两种工作流表示。应用草稿会记为一次编辑，可以在画布上撤销。切换代码视图前，请先应用或导出需要保存的改动。

### Python

通过本机服务打开工作台，点击「Python」查看按依赖顺序排列的拼图调用。把 `count=3` 改成 `count=5`，或为一块拼图改接上游变量。点击「应用到画布」或按 Ctrl+Enter 更新拼图。编辑器会保留同一 ID 的位置。转换失败时，按底部提示检查对应行，草稿和画布都会保留。

导入和导出使用 UTF-8 的 `.py` 文件。导出会先检查草稿，再把编辑器里的原文保存为 `workflow.py`。导出不会自动应用修改。重新从画布生成代码时，注释和排版不会写回。支持的语法及目录变量见[用 Python 调用拼图](python.md)。

在页面中选择本机文件时，读表参数引用服务内的临时副本。导出的脚本不含数据文件。要独立运行，请将 `file` 改为实际文件名，并在运行环境中指定数据目录。

### JSON

点击「JSON」，编辑器会显示画布已经应用的工作流。「导入 JSON」先把文件读到草稿区。按 Ctrl+Enter 或点击「应用到画布」，编辑器会检查草稿的结构和连线。出错时可以继续修改，画布保持不变。「恢复画布内容」会放弃草稿中的编辑。

「导出 JSON」保存编辑器里的内容。导出不会自动应用草稿。草稿允许有未连接的入口。实际运行时，目标拼图所依赖的入口和参数需要填写完整。

## 用 Python 运行导出的文件

将导出的 `workflow.gml.json` 放在项目根目录。只运行你信任的工作流，先检查数据源和参数。某些 sklearn 数据集函数需要联网。

使用「sklearn 内置数据集」起点时，在根目录打开 Python，运行以下代码查看评估指标。

```pycon
>>> from pathlib import Path
>>> from package.runtime.engine import run
>>> from package.shared.protocol.workflow import decode
>>> graph = decode(Path("workflow.gml.json").read_bytes())
>>> print(run(graph, target="report").metrics)
```

使用「本地表格」起点时，将表格放进项目根目录下的 `data` 文件夹。在导出的 JSON 里把读表拼图的 `params.file` 设成该目录下的文件名，例如 `样本.csv`。读入后，调用 `run(graph, target="profile", directory="data")` 查看列概览。自定义工作流可以把 `target` 换成详情面板「输出」下列出的引用。

## 本地验证

在仓库根目录执行以下命令。浏览器测试需要安装 sklearn 和 Playwright。测试使用临时浏览器读取本机构建产物，不需要启动开发服务。

```sh
npm --prefix package/frontend test
npm --prefix package/frontend run build
python -m pip install playwright
python -m playwright install chromium
python -m unittest discover -s package/frontend/e2e -p "check_*.py" -v
```

在画布上把「划分数据」改成 K 折，填写折数，切换到「本地表格」再切回来。应能看到刚填写的折数。将「合并列」拖到画布，默认显示两个入口，点击「添加输入」可继续接表。
