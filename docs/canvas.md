# 画布开发与验证

按[启动说明](../README.md#打开工作流画布)安装依赖。[前端目录](../package/frontend/)使用 React、TypeScript、React Flow 和 Vite。

## 从拼图目录到连线

1. Vite 启动或构建时运行 `python -m package.nodes.editor`。需要指定解释器时，把 `GML_PYTHON` 设为该解释器的绝对路径。安装或修改拼图后重新启动开发服务。
2. [工作流编辑函数](../package/frontend/workflow.ts)用[端口声明](ports.md)校验草稿。[画布](../package/frontend/Board.tsx)把输入引用画成连线。移动拼图更新 `layout`，接线更新 `inputs`。
3. [详情面板](../package/frontend/Inspector.tsx)列出类型匹配的上游出口。[参数表单](../package/frontend/Parameters.tsx)按拼图声明生成控件。改动在失去焦点或选择选项时应用，填写有误的值保留在输入框内。
4. [工作台](../package/frontend/App.tsx)用浏览器本地存储保存已应用的工作流。每个起点有独立草稿，刷新后恢复拼图、参数、连线和位置。撤销记录只保留在本次编辑中。

画布不会上传文件或执行图中的 Python 计算。工作流包含文件名和参数，请勿在参数中填写密钥。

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
