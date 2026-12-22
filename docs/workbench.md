# 启动 GML 工作台

GML 是面向机器学习的可视化编程环境。工作台 ZIP 包含构建好的画布和 Python 运行代码。只运行来自可信提交的工作台。

将整个 ZIP 解压到空目录，保留目录结构。请先安装 Python 3.11。首次安装依赖需要联网，运行工作台无需 Node.js。

## 在 Windows 上双击启动

双击解压目录中的 `script\start.bat`。脚本会在解压目录下创建 `.venv`、安装依赖并打开浏览器。下次双击会复用这个环境。使用时保留命令窗口，按 Ctrl+C 停止服务。

如果浏览器没有自动打开，请复制窗口中的地址到浏览器。浏览器按地址保存草稿。如果提示端口 8769 已被占用，脚本会改用其他端口。要继续编辑原地址的草稿，请回到原窗口，或在端口空闲后重新启动。

## 在终端中手动启动

打开终端，进入含有 `pyproject.toml` 的解压目录。使用 Python 3.11 创建虚拟环境。

```sh
python -m venv .venv
```

Windows PowerShell 用户运行 `.\.venv\Scripts\Activate.ps1`，macOS 或 Linux 用户运行 `source .venv/bin/activate`。在激活的环境中安装依赖并启动服务。

```sh
python -m pip install -e ".[sklearn]"
python -m package.runtime
```

打开终端显示的本机地址。按 Ctrl+C 停止服务。要重新打开草稿，请保留解压目录，使用同一浏览器和端口启动。临时上传的文件在服务退出后需要重新选择。

## 验收

1. 打开「sklearn 内置数据集」，选中「鸢尾花」，点击「运行至此」，核对 150 行数据和 5 个字段。
2. 点击「全部运行」，在结果栏查看评估指标，再选「预测表」检查每行预测。
3. 从左上角切换到「本地表格」，选择自己的 CSV、TSV、Parquet 或 JSONL 文件。检查列名和编号列。
4. 点击「导出运行包」，可以在其他电脑上复现当前工作流。该文件包含工作流和运行代码，详见解压目录中的 `docs/bundle.md`。本地数据、模型工件需要单独保存。

[使用与开发文档](https://github.com/JaneSmith540/Gml#readme)
