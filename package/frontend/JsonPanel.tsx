import { Check, Download, FolderOpen, RotateCcw, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { parseWorkflow, type Catalog, type Workflow } from './workflow.ts'
import './json.css'

type Props = {
  graph: Workflow
  catalog: Catalog
  onApply: (graph: Workflow) => void
  onClose: () => void
}

export function JsonPanel({ graph, catalog, onApply, onClose }: Props) {
  const source = JSON.stringify(graph, null, 2)
  const [draft, setDraft] = useState(source)
  const [error, setError] = useState('')
  const [reading, setReading] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const editor = useRef<HTMLTextAreaElement>(null)
  const gutter = useRef<HTMLPreElement>(null)
  const revision = useRef(0)
  const dirty = draft !== source

  useEffect(() => {
    if (!dirty) return
    function warn(event: BeforeUnloadEvent) {
      event.preventDefault()
      event.returnValue = true
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  function edit(text: string) {
    // 手动编辑或再次导入后，较早发起的文件读取不能覆盖草稿。
    revision.current++
    setReading(false)
    setError('')
    setDraft(text)
  }

  function replace(text: string) {
    edit(text)
    editor.current?.scrollTo(0, 0)
    editor.current?.focus()
  }

  async function open(input: HTMLInputElement) {
    const selected = input.files?.[0]
    input.value = ''
    if (!selected || (dirty && !confirm('用文件内容替换尚未应用的 JSON 草稿？'))) return
    const request = ++revision.current
    setReading(true)
    setError('')
    try {
      const bytes = await selected.arrayBuffer()
      if (request !== revision.current) return
      replace(new TextDecoder('utf-8', { fatal: true }).decode(bytes))
    } catch {
      if (request !== revision.current) return
      setReading(false)
      setError('无法读取文件，请选择使用 UTF-8 编码的 JSON 文件。')
    }
  }

  function close() {
    if (!dirty || confirm('放弃尚未应用的 JSON 草稿并返回画布？')) onClose()
  }

  function submit(action: 'apply' | 'export') {
    if (reading) return
    let workflow: Workflow
    try {
      workflow = parseWorkflow(draft, catalog)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '请检查工作流 JSON。')
      editor.current?.focus()
      return
    }
    if (action === 'apply') {
      onApply(workflow)
      return
    }
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([draft], { type: 'application/json' }))
    link.download = 'workflow.gml.json'
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  }

  return (
    <section className="gml-json" aria-label="工作流 JSON" onKeyDown={event => {
      if (event.nativeEvent.isComposing) return
      if (event.key === 'Escape') close()
      else if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') submit('apply')
      else return
      event.preventDefault()
      event.stopPropagation()
    }}>
      <div className="gml-json-actions">
        <strong>workflow.gml.json{dirty && ' *'}</strong>
        <input hidden type="file" accept=".json" ref={file} onChange={e => void open(e.currentTarget)} />
        <button onClick={() => file.current?.click()}><FolderOpen />导入 JSON</button>
        <button disabled={reading} onClick={() => submit('export')}><Download />导出 JSON</button>
        <button disabled={!dirty && !reading} onClick={() => {
          if (!dirty || confirm('用画布内容替换尚未应用的 JSON 草稿？')) replace(source)
        }}><RotateCcw />恢复画布内容</button>
        <button className="gml-json-apply" disabled={reading} onClick={() => submit('apply')}>
          <Check />应用到画布
        </button>
        <button aria-label="关闭 JSON 编辑器" onClick={close}><X /></button>
      </div>
      <div className="gml-json-code">
        <pre ref={gutter} aria-hidden="true">
          {Array.from({ length: draft.split('\n').length }, (_, i) => i + 1).join('\n')}
        </pre>
        <textarea ref={editor} autoFocus aria-label="工作流 JSON 草稿"
          spellCheck={false} wrap="off" value={draft} onChange={e => edit(e.target.value)}
          onScroll={e => {
            if (gutter.current) gutter.current.style.transform = `translateY(-${e.currentTarget.scrollTop}px)`
          }}
        />
      </div>
      <div className="gml-json-status">
        {error ? <span role="alert">{error}</span>
          : <span>{reading ? '正在读取文件…' : dirty ? '草稿尚未应用' : '与画布一致'}</span>}
        <span>Ctrl + Enter 应用到画布</span>
      </div>
    </section>
  )
}
