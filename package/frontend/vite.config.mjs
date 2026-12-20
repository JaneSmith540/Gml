import { execFileSync } from 'node:child_process'
import { defineConfig } from 'vite'

// 只在本机启动或构建时读取拼图声明，不向浏览器开放 Python 命令。
const catalog = execFileSync(process.env.GML_PYTHON ?? 'python', [
  '-B', '-X', 'utf8', '-m', 'package.nodes.editor',
], { cwd: new URL('../../', import.meta.url), encoding: 'utf8' })

export default defineConfig({
  base: './',
  define: { GML_CATALOG: JSON.stringify(JSON.parse(catalog)) },
})
