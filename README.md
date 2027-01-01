![GML 木纹拼图与横版标志](docs/brand/gml-banner.png)

# GML · Graphical Machine Learning

**面向机器学习的可视化编程环境**

GML 用拼图表示读取数据、处理特征、训练和预测等步骤。连线表示数据从哪块拼图流到哪块拼图。工作流保存为 JSON，方便查看和修改。

在画布中选中拼图，点击「运行至此」查看数据。Python 内核会复用已经算好的上游结果。

## 打开工作流画布

**直接试用**　打开 [GitHub Actions 的工作台检查](https://github.com/JaneSmith540/Gml/actions/workflows/checks.yml)，选择对应分支的一次成功运行，从页面底部的 Artifacts 下载 `gml-workbench.zip`，按[解压说明](docs/workbench.md)安装依赖并启动。画布已构建好，使用 Python 3.11 即可。

**从源码启动**　准备 Python 3.11 虚拟环境和 Node.js 24。在项目根目录激活虚拟环境，再运行以下命令。

```sh
python -m pip install -e ".[sklearn]"
npm --prefix package/frontend ci --ignore-scripts
npm --prefix package/frontend run build
python -m package.runtime
```

打开终端打印的本机地址。首次打开时，画布会放好鸢尾花示例的五块拼图。只安装基础依赖时，画布上有一块「读取本地表格」。想从空白画布开始，可以点击画布空白处，按 Ctrl+A 全选，再按 Delete 删除。下次用同一浏览器打开相同地址时，工作台会恢复保存的画布，清空后也不会重新放入示例。

**下次继续做同一个项目**　先建一个文件夹，例如「花种识别」。Windows 用户可把文件夹拖到 `script/start.bat` 上。也可以运行 `python -m package.runtime --project-dir "花种识别" --open`。下次打开同一个文件夹，就能继续使用画布、上传的表格和模型版本。详见[保存项目](docs/runtime.md#保存项目)。

1. 在示例中点击「鸢尾花」和「运行至此」，在下方查看 150 行数据。用右侧的翻页按钮查看更多行。
2. 点击「划分数据」，运行后在结果面板切换两张切片。选中「训练模型」，在「运行至此」旁选择「预测表」再运行。选中「评估模型」运行，查看准确率等指标。
3. 试用自己的数据时，从「添加拼图」中选择「读取本地表格」，点击「选择本机文件」。临时模式下，停止服务后需要重新选择文件。要直接读取已有目录或导出文件，见[本机服务参数](docs/runtime.md#启动本机服务)。

在「添加拼图」中点击「自定义拼图」，可以设置输入、输出和参数，编写 Python 函数并下载源码。请检查文件后再放入可信目录，具体步骤见[自定义拼图](docs/custom-pieces.md)。

想直接复用训练好的模型，可以从[对象栏](docs/canvas.md#用对象栏复用数据和模型)把指定版本拖到画布，再接到「预测新数据」。重启内核后仍可使用。停止工作台服务时，项目模式会保留对象，临时模式会清空对象。

点击拼图查看端口和参数。可以拖动端口接线，也可以在右侧选择输入拼图。按住 Ctrl 或 Command 点击多块拼图，按 Delete 删除，按 Ctrl+Z 或 Command+Z 撤销。选择一条连线后可以单独断开它。

按住 Ctrl 在空白处拖动可以框选拼图，按住 Ctrl 点击拼图可以补选或取消选中。按 Ctrl+C 复制或 Ctrl+X 剪切，再按 Ctrl+V 粘贴。不同本机端口也可以互相粘贴。只想在当前画布上多放一组时，点击「创建副本」。详见[画布快捷键](docs/canvas.md#选择和撤销)。

右键点击拼图可以重命名、复制或删除。右键点击画布空白处可以添加或粘贴拼图。右键点击连线可断开连接。

### 分享工作流

点击顶部的「导出」，根据对方的使用方式选择格式。两种文件都不包含本地数据和训练好的模型。

| 对方想做什么 | 选择 | 使用方法 |
|---|---|---|
| 在 GML 中继续编辑和运行 | 工作流（JSON） | 发送 `workflow.gml.json`。对方点击左上角的「导入工作流」，选择这个文件，核对数据源后点击「全部运行」。 |
| 在工作台外用 Python 运行 | 运行包（ZIP） | ZIP 包含工作流、运行代码和用到的自定义拼图源码。对方按[运行包说明](docs/bundle.md)安装依赖并运行。 |

导入 JSON 会替换当前工作流。画布上已有拼图时，工作台会先请你确认。导入后可以按 Ctrl+Z 撤销。要先查看或修改文件，可点击「JSON」和「导入 JSON」，检查草稿后再选择「应用到画布」。详见[导入和导出工作流](docs/canvas.md#导入和导出工作流)。

### 在画布和 Python 之间切换

在鸢尾花示例中，点击右上角「Python」。把 `load_iris` 改为 `load_wine`，按 Ctrl+Enter 应用到画布。选中数据源，点击「运行至此」，预览会显示 178 行葡萄酒数据。按 Ctrl+Z 可以撤销这次编辑。

「导入 Python」读取 `.py` 文件，「导出 Python」保存 `workflow.py`。编辑器只识别[支持的 GML 拼图调用](docs/python.md)，应用时不会运行脚本。需要完整保留画布布局和自定义名称时，请导出 JSON。

## 使用和开发

| 我想做什么 | 从这里开始 |
|---|---|
| 选择输入、查看分折结果、保存工件 | [画布操作](docs/canvas.md) · [本机服务参数](docs/runtime.md) |
| 用自己的数据训练和预测 | [Python 示例](docs/workflows.md) · [时间序列预测](docs/workflows.md#时间序列预测) · [逐折训练与评分](docs/workflows.md#逐折训练和评分) · [提交文件自检](docs/workflows.md#导出前核对提交文件) |
| 在画布里使用自己的函数 | [自定义拼图](docs/custom-pieces.md) · [端口类型](docs/ports.md) · [Python 互转](docs/python.md) |
| 理解代码、贡献拼图 | [架构图](docs/architecture.md) · [开发指南](docs/development.md) · [友好报错](docs/errors.md) |
| 设计和评审工作台界面 | [界面与交互设计原则](docs/ui-design.md) |
| 提交改动 | [贡献指南](CONTRIBUTING.md) · [中文写作约定](docs/writing-guide.md) |

## 运行测试

```sh
python -B -m unittest discover -v
```

查看[分模块测试](docs/development.md#验证改动)或[在本机复现自动检查](docs/verification.md)。

## 许可证

[Apache License 2.0](LICENSE)
