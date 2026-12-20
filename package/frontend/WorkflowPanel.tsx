import { Check, Download, FolderOpen, RotateCcw, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { send } from './runtime'
import { parseWorkflow, type Catalog, type Workflow } from './workflow.ts'
import './editor.css'

export type Language = 'JSON' | 'Python'

type Props = {
  language: Language
  graph: Workflow
  catalog: Catalog
  onApply: (graph: Workflow) => void
  onClose: () => void
}

export function WorkflowPanel({ language, graph, catalog, onApply, onClose }: Props) {
  const python = language === 'Python'
  const filename = python ? 'workflow.py' : 'workflow.gml.json'
  const [source, setSource] = useState(() => python ? undefined : JSON.stringify(graph, null, 2))
  const [draft, setDraft] = useState(source ?? '')
  const [error, setError] = useState('')
  const [pending, setPending] = useState('')
  const file = useRef<HTMLInputElement>(null)
  const editor = useRef<HTMLTextAreaElement>(null)
  const gutter = useRef<HTMLPreElement>(null)
  const revision = useRef(0)
  const dirty = draft !== (source ?? '')

  const generate = useCallback(async () => {
    const request = ++revision.current
    setPending('正在生成 Python…')
    setError('')
    try {
      const result = await send<{ source: string }>('python/generate', { graph })
      if (request !== revision.current) return
      setSource(result.source)
      setDraft(result.source)
    } catch (cause) {
      if (request === revision.current) setError((cause as Error).message)
    } finally {
      if (request === revision.current) setPending('')
    }
  }, [graph])

  useEffect(() => {
    if (python) void generate()
    return () => { revision.current++ }
  }, [python, generate])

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
    // 只接受当前草稿的文件读取与转换结果。
    revision.current++
    setPending('')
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
    if (!selected || (dirty && !confirm(`用文件内容替换尚未应用的 ${language} 草稿？`))) return
    const request = ++revision.current
    setPending('正在读取文件…')
    setError('')
    try {
      const bytes = await selected.arrayBuffer()
      if (request !== revision.current) return
      replace(new TextDecoder('utf-8', { fatal: true }).decode(bytes))
    } catch {
      if (request !== revision.current) return
      setPending('')
      setError(`无法读取文件，请选择使用 UTF-8 编码的 ${language} 文件。`)
    }
  }

  function close() {
    if (dirty && !confirm(`放弃尚未应用的 ${language} 草稿并返回画布？`)) return
    revision.current++
    onClose()
  }

  function restore() {
    if (dirty && !confirm(`用画布内容替换尚未应用的 ${language} 草稿？`)) return
    if (source === undefined) void generate()
    else replace(source)
  }

  async function submit(action: 'apply' | 'export') {
    if (pending) return
    const request = ++revision.current
    setError('')
    let workflow: Workflow
    try {
      let text = draft
      if (python) {
        setPending('正在检查拼图和连线…')
        const response = await send<{ graph: Workflow }>('python/parse', { source: draft, base: graph })
        if (request !== revision.current) return
        text = JSON.stringify(response.graph)
      }
      workflow = parseWorkflow(text, catalog)
    } catch (cause) {
      if (request !== revision.current) return
      setError(cause instanceof Error ? cause.message : `请检查工作流 ${language}。`)
      editor.current?.focus()
      return
    } finally {
      if (request === revision.current) setPending('')
    }
    if (action === 'apply') {
      onApply(workflow)
      return
    }
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([draft], { type: python ? 'text/x-python' : 'application/json' }))
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  }

  return (
    <section className="gml-editor" aria-label={`工作流 ${language}`} onKeyDown={event => {
      if (event.nativeEvent.isComposing) return
      if (event.key === 'Escape') close()
      else if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') submit('apply')
      else return
      event.preventDefault()
      event.stopPropagation()
    }}>
      <div className="gml-editor-actions">
        <strong>{filename}{dirty && ' *'}</strong>
        <input hidden type="file" accept={python ? '.py' : '.json'} ref={file} onChange={e => void open(e.currentTarget)} />
        <button aria-label={`导入 ${language}`} onClick={() => file.current?.click()}><FolderOpen />导入 {language}</button>
        <button aria-label={`导出 ${language}`} disabled={!!pending} onClick={() => submit('export')}><Download />导出 {language}</button>
        <button disabled={!dirty && !pending && source !== undefined} onClick={restore}><RotateCcw />恢复画布内容</button>
        <button aria-label="应用到画布" className="gml-editor-apply" disabled={!!pending} onClick={() => submit('apply')}>
          <Check />应用到画布
        </button>
        <button aria-label={`关闭 ${language} 编辑器`} onClick={close}><X /></button>
      </div>
      <div className="gml-editor-code">
        <pre ref={gutter} aria-hidden="true">
          {Array.from({ length: draft.split('\n').length }, (_, i) => i + 1).join('\n')}
        </pre>
        <textarea ref={editor} autoFocus aria-label={`工作流 ${language} 草稿`}
          spellCheck={false} wrap="off" value={draft} onChange={e => edit(e.target.value)}
          onScroll={e => {
            if (gutter.current) gutter.current.style.transform = `translateY(-${e.currentTarget.scrollTop}px)`
          }}
        />
      </div>
      <div className="gml-editor-status">
        {error ? <span role="alert">{error}</span>
          : <span role="status">{pending || (dirty ? '草稿尚未应用' : '与画布一致')}</span>}
        {python && <span>支持 GML 拼图调用。应用时不会执行代码。</span>}
        <span>Ctrl + Enter 应用到画布</span>
      </div>
    </section>
  )
}
