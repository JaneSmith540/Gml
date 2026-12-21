# 独立运行 GML 工作流

运行包保存了工作流、Python 代码、运行所需的 GML 源码和依赖清单。导出时不会执行拼图，也不会复制数据文件、模型或运行结果。分享前请检查文件名、参数、注释和自定义拼图源码，避免泄露敏感信息。只安装和运行来自可信来源的包。

## 运行

将 ZIP 解压到空目录。打开终端，进入解压目录，使用 Python 3.11 或更高版本，在独立的虚拟环境中安装依赖。

```sh
python -m pip install -r requirements.txt
python run.py
```

`run.py` 读取 `workflow.gml.json`，按依赖关系运行全部分支。终端显示每块拼图的摘要和评估指标。需要下载的 sklearn 数据集由相应拼图在运行时获取。

## 指定输入和输出

使用「读取本地表格」时，请先把文件放进解压目录下的 `data/`。文件名见 `workflow.gml.json` 中对应拼图的 `params.file`。

浏览器上传的文件名可能带有前缀，例如 `0123456789ab-样本.csv`。脚本优先使用完整文件名。若只有一份同名文件，也可以直接放入 `样本.csv`。如果上传了多份原名相同的文件，请分别保留完整文件名，以免读错数据。

「导出文件」把 CSV 写入 `output/`。目录不存在时脚本会创建它。再次运行时，请使用空的输出目录，已有文件会保留，遇到重名会停止运行。

也可以在命令行指定其他目录。

```sh
python run.py --data-dir ./tables --output-dir ./results
```

## 阅读和修改

- `workflow.gml.json` 是运行入口读取的工作流。调整拼图或参数后，重新运行 `python run.py`。
- `workflow.py` 展示导出时对应的 Python 调用和注释。它与 JSON 相互独立。直接执行这个文件时，按需设置环境变量 `GML_DATA_DIR` 和 `GML_OUTPUT_DIR`，输入文件要使用完整文件名，输出目录需要事先创建。
- `pieces/` 只在工作流引用自定义拼图时出现。它包含用到的拼图源码，声明的额外依赖列在 `requirements.txt`。运行 `run.py` 时会自动加载。直接执行 `workflow.py` 时，请设置环境变量 `GML_PIECES_DIR` 指向这个目录。
- `package/` 包含拼图和执行引擎源码。GML 的 Apache License 2.0 许可证见 `LICENSE`。
