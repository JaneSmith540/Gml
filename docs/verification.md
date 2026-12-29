# 在本机复现自动检查

[工作台检查](../.github/workflows/checks.yml)在 PR 创建或推送提交时、推送到 `master` 时运行。也可以在 GitHub Actions 中选择分支并手动触发。每个任务只读取仓库内容。负责关闭不合格提交的[格式检查](../.github/workflows/submission-policy.yml)独立运行。

## 运行 Python 测试

先用 Python 3.11 创建并激活虚拟环境。在仓库根目录执行以下命令。

```sh
python -m pip install -e ".[sklearn]" ruff==0.12.0
python -m ruff check package tests script
python -B -m unittest discover -v
```

Linux 和 Windows 都运行带有 sklearn 的完整测试。要复现 Linux 的基础依赖检查，在另一个空的虚拟环境中将第一行的 `".[sklearn]"` 换成 `.`。需要 sklearn 的测试会跳过。

## 核对 sklearn 算法覆盖情况

使用 scikit-learn 1.8.0 时，`all_estimators()` 公开 208 个估计器。排除已弃用的 `PassiveAggressiveClassifier` 和 `PassiveAggressiveRegressor`，共核对 206 个。一个模型能完成多种任务时只计一次。

| 入口 | 数量 | 核对方式 |
|---|---:|---|
| 训练模型 | 43 个分类器、54 个回归器 | 比对类名和实际类型，逐个训练，检查新样本的预测值和概率 |
| [算法处理](sklearn-operations.md) | 109 个其他估计器 | 核对拼图目录，按输入要求逐个运行，检查实例、拟合状态和输出表 |

```sh
python -B -m unittest tests.test_sklearn_predictors tests.test_sklearn_operations package.nodes.operation.test_operation
```

这里检查的是内置目录中的估计器和默认参数能否使用。独立函数、实验性接口和全部参数组合不在这项测试范围内。算法是否适合某个数据集，还要用验证集评估。

## 检查画布和浏览器

浏览器任务使用 Ubuntu 24.04。请准备带有 sklearn 的虚拟环境和 Node.js 24。在项目根目录运行以下命令。Linux 中需要一并安装浏览器系统依赖时，将安装浏览器的命令换成 `python -m playwright install --with-deps chromium`。

```sh
node --test .github/scripts/*.test.cjs
python -m pip install playwright==1.58.0
npm --prefix package/frontend ci --ignore-scripts
npm --prefix package/frontend test
npm --prefix package/frontend run build -- --manifest
python -m playwright install chromium
python -B -m unittest discover -s package/frontend/e2e -p "check_*.py" -v
```

浏览器测试使用构建好的画布和独立的临时服务。修改内置拼图声明或前端代码后，请重新构建。

## 生成工作台压缩包

使用 Git 检出的项目。完成上方构建和浏览器测试后，在仓库根目录运行以下命令。

```sh
python -B script/build_workbench.py
python -B script/check_workbench.py
```

[打包脚本](../script/build_workbench.py)读取 Git 登记的运行代码和 Vite 构建清单，生成 `dist/gml-workbench.zip`。请先用 `--manifest` 重新构建，确保清单和运行代码对应同一次修改。压缩包包含 Python 运行代码、画布、依赖声明、使用说明和许可证。

[解压检查](../script/check_workbench.py)在临时目录启动工作台，读取鸢尾花，导出单个工作流并打开自定义拼图编辑器。请只对自己构建的工作台执行此检查。

在 GitHub Actions 中，所有 Python 任务通过后，画布任务依次完成构建、浏览器验证、打包和解压检查。检查成功后提供工作台 ZIP，保留 14 天。下载前请确认工作流对应的分支和提交。工作台启动步骤见[解压说明](workbench.md)。

## 只复查验收流程

在完整环境中执行以下命令。第二条命令需要已构建的画布和 Chromium。

```sh
python -B -m unittest tests.test_acceptance -v
python -B -m unittest discover -s package/frontend/e2e -p "check_portable.py" -v
```

| 场景 | 测试核对的结果 |
|---|---|
| sklearn 糖尿病数据集 | 四折回归覆盖全部 442 个样本，整体平均绝对误差与落盘预测一致。关闭内核后，恢复的模型和预处理器可以复现指定折的结果。 |
| 本地 CSV | 三折分类后预测无标签数据。错误模板定位到第 2 行且不生成提交文件。修正模板后，编号保留前导零，概率按模板顺序排列。 |
| 自定义拼图 | 全部运行后检查命名出口，取消打包时不会发出下载请求。确认后，运行包只附带引用的自定义拼图，解压后能够独立执行。 |

测试使用内置数据和临时生成的文件。[Python 验收测试](../tests/test_acceptance.py)与[浏览器验收测试](../package/frontend/e2e/check_portable.py)均可单独运行。
