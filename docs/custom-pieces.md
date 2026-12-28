# 自定义拼图

每个 Python 文件声明一块拼图。工作流按标识和版本引用它，例如 `custom.AddRowIndex@1`。两个版本可以放在同一个目录里，现有工作流继续使用指定的版本。发布修改时增加版本号，保留仍在使用的文件。

## 用画布编辑

1. 打开「添加拼图」里的「自定义拼图」。从「添加行号」开始，填写标识、名称、版本和说明。
2. 添加输入、输出和参数。端口可选内置类型，也能直接填写自定义类型名。在「Python 函数体」里写计算逻辑，右侧可核对完整源码。
3. 点击「下载 .py」。检查源码后，把文件放入受信任的拼图目录。安装和使用方法见下文。
4. 继续编辑时，点击「打开 .py」选择本编辑器导出的文件，版本号会自动增加。文件在浏览器中解析，只有启动服务时指定的目录能提供可执行拼图。

也可以在本机直接写 Python。手写的文件由服务读取，编辑器只重开自己生成的文件。

## 写一块拼图

将下面的代码保存为 `pieces/AddRowIndex_v1.py`。

```python
PIECE = {
    "id": "AddRowIndex",
    "version": 1,
    "label": "添加行号",
    "description": "按原表顺序添加一列「行号」。",
    "inputs": {"data": {"label": "数据表", "type": "Table"}},
    "outputs": {"output": {"label": "结果表", "type": "Table"}},
    "params": {"start": {"label": "起始行号", "kind": "int", "default": 1, "min": 0}},
    "requirements": [],
}


def execute(data, start):
    return data.with_row_index("行号", offset=start)
```

`PIECE` 使用 Python 字面量。标识、端口名和参数名由英文字母、数字和下划线组成，字母开头，最多 48 个字符。请避开 Python 关键字、`constructor` 和 `prototype`。参数支持整数、浮点数和文本，分别写成 `int`、`float` 和 `text`。用 `requirements` 列出额外的依赖，例如 `["numpy"]`。在运行前自行安装依赖。

## 在画布中运行

在项目根目录执行 `python -m package.runtime --pieces-dir pieces`。打开「添加拼图」，在「我的拼图」中选择「添加行号 · v1」，把「数据表」接到鸢尾花。点击「运行至此」查看行号。切到 Python 时，调用中的 `custom.AddRowIndex@1` 指定了要使用的版本。

浏览器收到拼图声明。运行、重新启动内核和转换 Python 使用服务启动时读取的同一份源码。添加或替换文件后，请重启本机服务并刷新原页面，无需重新构建前端。

## 在 Python 中运行

只加载你信任的文件。拼图在本机以当前用户权限运行，可以读写文件和访问网络。拼图库只解析声明，执行工作流时才运行用到的代码。修改文件后请重启进程。建议使用独立目录，只放已检查的拼图文件。

```python
from pathlib import Path
from package.nodes.custom import load_pieces, use_pieces
from package.runtime import steps as ml

with use_pieces(load_pieces(Path("pieces"))):
    data = ml.sklearn_dataset()
    result = ml.custom("custom.AddRowIndex@1", data=data, start=1)
    print(result.head())
```

也可以将环境变量 `GML_PIECES_DIR` 设为拼图目录，直接运行工作流脚本。加载器只读该目录顶层的 `.py` 文件，跳过符号链接和以点或下划线开头的文件。

## 声明对象类型

手写 `PIECE` 时，可以将单个端口的 `type` 写成字典，字段与[端口声明](ports.md)相同。例如，`inputs` 字段可以接收图文特征和一个已就绪的预测模型。

```json
{
    "data": {
        "label": "图文特征",
        "type": {"kind": "Data", "format": "Tensor", "modalities": ["image", "text"]}
    },
    "model": {
        "label": "已训练模型",
        "type": {"kind": "Model", "state": "ready", "capabilities": ["predict"]}
    }
}
```

模型入口还可指定 `role` 和 `provider`。例如，损失函数入口写成 `{"kind": "Model", "role": "loss", "state": "definition"}`。如果接入的出口声明了 `optimizer`，画布会提示角色不匹配。自定义拼图保留连线，执行函数仍需检查传入的对象。旧写法 `Table`、`Model:predict` 继续可用。画布的拼图编辑器仍使用字符串写法。

## 传递数据

- `Table` 对应 Polars 数据表。也可以声明自定义格式，例如 `RowIds`，或用 `Model:predict` 表示提供预测方法的模型。选择 `Any` 可接收任意 Python 对象。涉及自定义端口时，类型不一致会提示，执行器仍尝试传递原对象。拼图代码负责处理实际输入。内置「预测新数据」需要「训练模型」提供的 GML 模型。自定义模型可接入另一块自定义拼图，在函数里调用模型的预测方法。
- 只有一个名为 `output` 的出口时，直接返回对象。其他情况返回以出口名为键的字典。例如声明 `table` 和 `ids` 两个出口，返回 `{"table": data, "ids": data["行号"].to_list()}`。下游分别读取 `result.table` 和 `result.ids`。
- 原生对象可以直接传给下一块拼图。常见数据表和模型沿用内置预览，其他对象只显示类型或简单值。每次运行都会重新执行用到的自定义拼图。请避免原地修改上游缓存的对象。
