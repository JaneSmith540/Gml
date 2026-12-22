# 开发指南

先按 [README](../README.md) 安装依赖并启动工作台，再对照[架构图](architecture.md)追踪一次运行。以下命令都在仓库根目录执行。

## 选择开发环境

- **前端**使用 TypeScript、React 和 React Flow，构建工具为 Vite。用 Node.js 24 执行 `npm --prefix package/frontend run dev` 可单独开发画布。依赖见 [package.json](../package/frontend/package.json)。
- **本机服务与内核**使用 Python 3.11 或更高版本。Polars 负责表格，Dask 负责调度，`sklearn` 可选依赖提供数据集和建模功能。依赖见 [pyproject.toml](../pyproject.toml)。
- **联调**需要本机服务提供运行、上传和 Python 转换接口。修改前端或内置拼图声明后，重新执行 `npm --prefix package/frontend run build`，再重启 `python -m package.runtime`。Vite 通过 `GML_PYTHON` 指定的解释器读取内置拼图目录，未设置时使用 `python`。

## 按任务找源码

表中的路径相对于对应目录。根目录的 `tests/` 存放跨模块测试，`.github/` 存放协作规则和自动化任务。

| 任务 | 目录 | 从这些文件开始 |
|---|---|---|
| 调整画布、连线和右键菜单 | [frontend](../package/frontend/) | `App.tsx`、`Board.tsx`、`PieceCard.tsx`、`BoardMenu.tsx` |
| 修改拼图库、详情和参数 | [frontend](../package/frontend/) | `Library.tsx`、`Inspector.tsx`、`Parameters.tsx`、`PieceDesigner.tsx` |
| 检查草稿、撤销和复制 | [frontend](../package/frontend/) | `workflow.ts`、`graphValidation.ts`、`ports.ts`、`useCanvasHistory.ts`、`useCanvasClipboard.ts` |
| 追踪运行请求和结果 | [frontend](../package/frontend/) | `RunControls.tsx`、`runtime.ts`、`ResultPanel.tsx`、`ResultActions.tsx` |
| 查找拼图及其声明 | [nodes](../package/nodes/) | `catalog.py` 绑定函数，`editor.py` 输出画布目录，`ports.py` 输出端口声明 |
| 检查工作流和类型 | [shared/protocol](../package/shared/protocol/) | `workflow.py`、`ports.py`、`data.py`、`model.py` |
| 处理行号、分折、特征和模型 | [shared](../package/shared/) | `rows.py`、`folds.py`、`preprocessing.py`、`training.py`、`prediction.py` |
| 定位错误和中文提示 | [shared/_error](../package/shared/_error/) | `base.py` 定义错误结构，按功能查找 `node.py`、`files.py` 等文件 |
| 修改服务、内核、调度和缓存 | [runtime](../package/runtime/) | `__main__.py`、`server.py`、`kernel.py`、`engine/run.py`、`engine/session.py` |
| 追踪 Python 与画布的转换 | [runtime](../package/runtime/) | `steps.py` 和 `python_view/` 下的 `generate.py`、`parse.py`、`comments.py` |
| 查看、比较和保存结果 | [runtime](../package/runtime/) | `preview.py`、`comparison.py`、`download.py`、`save.py`、`artifacts/` |
| 导出独立运行包 | [runtime/bundle](../package/runtime/bundle/) | `__init__.py` 负责生成 ZIP，`runner.py` 是解压后的 `run.py` |

## 增加一块内置拼图

如果只想在自己的项目里试验函数，可以直接使用[自定义拼图](custom-pieces.md)。向内置拼图库贡献功能时，可以对照[「取前几行」](../package/nodes/first_rows/)完成以下步骤。

1. 在 `package/nodes/` 下建立拼图目录，添加 `__init__.py`。在 `definition.py` 定义带版本号的 `TYPE` 和 `SPEC`，声明显示名、说明、分类、输入、输出和参数。示例中的 `table.FirstRows@1` 接收表格 `data`，参数 `count` 默认为 10。
2. 在 `execute.py` 编写函数。形参名和默认值与声明保持一致。避免原地修改共享的上游结果。改变行数时同步处理原行号，示例调用了 [rows.head](../package/shared/rows.py)。
3. 在 `preview.py` 提供预览。普通表格可以复用 [table_preview.py](../package/shared/table_preview.py)。若返回新的对象类型，在 [runtime/preview.py](../package/runtime/preview.py) 补充预览分派。需要下载表格时还要检查 `result_table`。
4. 在 [catalog.py](../package/nodes/catalog.py) 绑定声明和执行函数。在 [steps.py](../package/runtime/steps.py) 暴露 Python 函数并登记 `NAMES`。用 `python -m package.nodes.editor` 检查画布能否读到这块拼图。
5. 更新[运行包源码清单](../package/runtime/bundle/__init__.py)中的 `_sources()`，包含拼图和新增依赖模块。使用 scikit-learn 时检查 `SKLEARN` 集合，保证解压后的依赖清单完整。
6. 为拼图补充正常输入和错误输入的测试。把显式报错和异常处理放到 [shared/_error](../package/shared/_error/) 中，参见[友好报错](errors.md)。

## 验证改动

| 范围 | 测试位置 | 示例命令 |
|---|---|---|
| 单块拼图 | 拼图目录下的 `test_*.py` | `python -B -m unittest package.nodes.first_rows.test_first_rows` |
| 拼图注册、Python 转换和运行包 | [tests](../tests/) | `python -B -m unittest tests.test_editor_catalog tests.test_python_generation tests.test_python_import tests.test_bundle` |
| 前端工作流编辑 | `package/frontend/*.test.mjs` | `npm --prefix package/frontend test` |
| 浏览器交互 | [frontend/e2e](../package/frontend/e2e/) | `python -B -m unittest discover -s package/frontend/e2e -p "check_run.py" -v` |

浏览器测试需要先构建前端并安装 Playwright 和 Chromium，见[本机验证步骤](verification.md)。提交前请核对[贡献指南](../CONTRIBUTING.md)中的分支名称、提交说明和测试要求。
