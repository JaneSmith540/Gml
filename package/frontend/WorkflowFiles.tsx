import { useLayoutEffect, useRef, useState } from 'react'
import { Braces, ChevronDown, Download, FileArchive, FolderOpen } from 'lucide-react'
import { CanvasMenu } from './CanvasMenu'
import { parseWorkflow, type Catalog, type Workflow } from './workflow'

export async function readText(file: File) {
  return new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
}

export function downloadText(text: string, filename: string) {
  const type = filename.endsWith('.py') ? 'text/x-python' : 'application/json'
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([text], { type }))
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

type ImportProps = {
  graph: Workflow
  catalog: Catalog
  disabled: boolean
  onImport: (graph: Workflow) => void
  warn: (message: string) => void
}

export function ImportWorkflow({ graph, catalog, disabled, onImport, warn }: ImportProps) {
  const input = useRef<HTMLInputElement>(null)
  const revision = useRef(0)
  // 等待读取期间若用户已编辑画布或开始运行，过期的文件不能替换当前工作流。
  useLayoutEffect(() => () => { revision.current++ }, [graph, disabled])

  async function open(field: HTMLInputElement) {
    const file = field.files?.[0]
    field.value = ''
    if (!file || disabled) return
    const request = ++revision.current
    if (!file.name.toLowerCase().endsWith('.json')) {
      warn('请选择工作流 JSON 文件。使用运行包时，请先解压并选择 workflow.gml.json。')
      return
    }
    let text: string
    try {
      text = await readText(file)
    } catch {
      if (request === revision.current) warn('无法读取文件，请选择使用 UTF-8 编码的工作流 JSON 文件。')
      return
    }
    if (request !== revision.current) return
    let next: Workflow
    try {
      next = parseWorkflow(text, catalog)
    } catch (error) {
      warn((error as Error).message)
      return
    }
    const hasContent = Object.keys(graph.nodes).length || Object.keys(graph.groups ?? {}).length
      || Object.keys(graph.definitions ?? {}).length || graph.comments
    if (hasContent && !window.confirm('用「' + file.name + '」替换整个工作流？导入后可以撤销，不会自动运行。')) return
    onImport(next)
  }

  return <>
    <input ref={input} hidden type="file" accept=".json,application/json" onChange={e => void open(e.currentTarget)} />
    <button className="import-workflow" aria-label="导入工作流" title="导入工作流（JSON）"
      disabled={disabled} onClick={() => input.current?.click()}><FolderOpen />导入工作流</button>
  </>
}

type ExportProps = { graph: Workflow; disabled: boolean; packing: boolean; bundle?: () => void }

export function ExportWorkflow({ graph, disabled, packing, bundle }: ExportProps) {
  const [trigger, setTrigger] = useState<HTMLButtonElement>()
  const empty = !Object.keys(graph.nodes).length
  return <>
    <button aria-label="导出" aria-haspopup="menu" aria-expanded={!!trigger} disabled={disabled}
      title="导出运行包或工作流" onClick={event => setTrigger(trigger ? undefined : event.currentTarget)}>
      <Download />{packing ? '正在打包…' : '导出'}<ChevronDown className="export-arrow" />
    </button>
    {trigger && <CanvasMenu trigger={trigger} onClose={() => setTrigger(undefined)}
      items={[
        { label: '运行包（ZIP）', icon: FileArchive, disabled: !bundle || empty, action: () => bundle?.(),
          description: !bundle ? '请先启动本机服务' : empty ? '请先添加拼图' : '在工作台外用 Python 运行' },
        { label: '工作流（JSON）', icon: Braces, description: '在 GML 中打开和编辑',
          action: () => downloadText(JSON.stringify(graph, null, 2), 'workflow.gml.json') },
      ]} />}
  </>
}
