import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ReactFlowProvider, useReactFlow } from '@xyflow/react'
import { Braces, Check, Code2, Folder, Plus, Redo2, RotateCw, Trash2, Undo2, X } from 'lucide-react'
import { ResultPanel } from './ResultPanel'
import { useRuntime } from './runtime'
import { Board } from './Board'
import { WorkflowPanel, type Language } from './WorkflowPanel'
import { Library } from './Library'
import { Inspector } from './Inspector'
import { position, starter, title, type Start } from './starter'
import { connect, disconnect, links, parseWorkflow, removeBlocks,
  type Catalog, type Link, type Point, type Workflow } from './workflow'

const key = (start: Start) => 'gml.canvas.' + start
function openDraft(catalog: Catalog, start: Start) {
  try {
    const saved = localStorage.getItem(key(start))
    return { graph: saved ? parseWorkflow(saved, catalog) : starter(start), writable: true }
  } catch {
    // 保留无法解析的草稿。例如构建环境可能暂时缺少某个数据源。
    return { graph: starter(start), writable: false }
  }
}

export function App({ catalog }: { catalog: Catalog }) {
  const hasSklearn = Boolean(catalog['dataset.Sklearn@1'])
  const chosen = new URLSearchParams(location.search).get('template')
  const [start, setStart] = useState<Start>(chosen === 'empty' ? 'empty'
    : chosen === 'local' || !hasSklearn ? 'local' : 'sklearn')
  return <ReactFlowProvider key={start}>
    <Workspace catalog={catalog} start={start} switchTo={value => {
      const url = new URL(location.href)
      url.searchParams.set('template', value)
      history.replaceState(null, '', url)
      setStart(value)
    }} />
  </ReactFlowProvider>
}

type Props = { catalog: Catalog; start: Start; switchTo: (value: Start) => void }
function Workspace({ catalog, start, switchTo }: Props) {
  const [initial] = useState(() => openDraft(catalog, start))
  const [saved, setSaved] = useState(initial.writable)
  const [editing, setEditing] = useState<Language>()
  const [library, showLibrary] = useState(false)
  const [selected, select] = useState(() => Object.keys(initial.graph.nodes).slice(0, 1))
  const [notice, warn] = useState('')
  const board = useRef<HTMLDivElement>(null)
  const { screenToFlowPosition, fitView } = useReactFlow()
  const [{ steps, cursor }, setTimeline] = useState({ steps: [initial.graph], cursor: 0 })
  const graph = steps[cursor]
  const runtime = useRuntime(start, graph)
  const locked = Boolean(editing) || runtime.busy
  const hasPanel = Boolean(runtime.result)
  const [resultId, output] = runtime.result?.target.split('.') ?? []
  const source = graph.nodes[resultId]
  const piece = source && catalog[source.type]
  const resultName = source && [title(source, piece), piece.outputLabels[output]].filter(Boolean).join(' · ')
  const alert = notice || runtime.error
  useEffect(() => {
    if (!hasPanel || editing) return
    const frame = requestAnimationFrame(() => {
      const padding = (board.current?.clientHeight ?? 0) > 500
        ? { top: '74px' as const, bottom: '62px' as const, x: '7%' as const } : 0.18
      void fitView({ padding, maxZoom: 1.15 })
    })
    return () => cancelAnimationFrame(frame)
  }, [hasPanel, fitView, editing])
  const edges = useMemo(() => links(graph, catalog), [graph, catalog])
  const active = selected.filter(id => Object.hasOwn(graph.nodes, id))
  const id = active.length === 1 ? active[0] : undefined
  const block = id ? graph.nodes[id] : undefined

  useEffect(() => {
    if (!initial.writable) return
    try {
      localStorage.setItem(key(start), JSON.stringify(graph))
      setSaved(true)
    } catch { setSaved(false) }
  }, [start, graph, initial])

  const apply = useCallback((next: Workflow) => {
    try {
      const text = JSON.stringify(next)
      const checked = parseWorkflow(text, catalog)
      setTimeline(prev => {
        if (text === JSON.stringify(prev.steps[prev.cursor])) return prev
        const steps = [...prev.steps.slice(0, prev.cursor + 1), checked].slice(-51)
        return { steps, cursor: steps.length - 1 }
      })
      warn('')
    } catch (e) { warn((e as Error).message) }
  }, [catalog])

  function move(delta: number) {
    setTimeline(({ steps, cursor }) => ({
      steps, cursor: Math.max(0, Math.min(steps.length - 1, cursor + delta)),
    }))
    warn('')
  }
  function remove() {
    if (!active.length) return
    apply(removeBlocks(graph, active))
    select([])
  }

  useEffect(() => {
    if (editing) return
    function handle(e: KeyboardEvent) {
      if (e.key === 'Escape') { showLibrary(false); warn('') }
      if (e.target instanceof HTMLElement && e.target.closest('input,select,textarea,[contenteditable]')) return
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        move(e.shiftKey ? 1 : -1)
      } else if (e.key === 'Delete' && active.length) {
        e.preventDefault()
        remove()
      }
    }
    window.addEventListener('keydown', handle)
    return () => window.removeEventListener('keydown', handle)
  })

  function add(type: string, at?: Point) {
    if (Object.keys(graph.nodes).length >= 256) { warn('工作流最多包含 256 块拼图。'); return }
    const stem = type.split('.')[1].split('@')[0].toLowerCase()
    let name = stem
    for (let n = 2; Object.hasOwn(graph.nodes, name); n++) name = stem + n
    const rect = board.current!.getBoundingClientRect()
    const point = at ?? screenToFlowPosition({ x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 })
    point.x -= 134
    point.y -= 75
    if (!at) {
      const used = Object.keys(graph.nodes).map((k, i) => position(graph, k, i))
      while (used.some(p => Math.abs(p.x - point.x) < 270 && Math.abs(p.y - point.y) < 180)) point.y += 212
    }
    apply({ ...graph, layout: { ...graph.layout, [name]: point }, nodes: { ...graph.nodes, [name]: { type } } })
    select([name])
    showLibrary(false)
  }
  function wire(edge: Link, remove = false) {
    try { apply(remove ? disconnect(graph, edge) : connect(graph, catalog, edge)) }
    catch (e) { warn((e as Error).message) }
  }

  return <>
    <header className="header">
      <span className="brand"><img src="./mark.svg" alt="" />GML</span>
      <Folder size={17} />
      <select aria-label="工作流起点" disabled={locked} value={start} onChange={e => switchTo(e.target.value as Start)}>
        {catalog['dataset.Sklearn@1'] && <option value="sklearn">sklearn 内置数据集</option>}
        <option value="local">本地表格</option><option value="empty">空白工作流</option>
      </select>
      <span className="saved">{saved ? <><Check size={15} />画布已保存到此浏览器</> : '草稿未保存，请检查浏览器存储或拼图依赖'}</span>
      {runtime.enabled && <button aria-label="重启内核" title="重启内核" onClick={runtime.reset} disabled={locked}>
        <RotateCw /><span>重启内核</span>
      </button>}
      {runtime.enabled && <button aria-label="Python" disabled={locked} onClick={() => { showLibrary(false); setEditing('Python') }}>
        <Code2 />Python
      </button>}
      <button aria-label="JSON" disabled={locked} onClick={() => { showLibrary(false); setEditing('JSON') }}>
        <Braces />JSON
      </button>
    </header>
    <main>
      {editing ? <WorkflowPanel language={editing} graph={graph} catalog={catalog} onClose={() => setEditing(undefined)}
        onApply={next => {
          apply(next)
          select(Object.keys(next.nodes).slice(0, 1))
          setEditing(undefined)
        }} /> : <>
        <div className="board" ref={board}>
          <Board catalog={catalog} graph={graph} links={edges} selected={selected}
            select={select} wire={wire} apply={apply} add={add} />
          <div className="toolbar">
            <button className="primary" onClick={() => showLibrary(!library)}><Plus />添加拼图</button>
            <button disabled={!cursor} aria-label="撤销" title="撤销 Ctrl+Z" onClick={() => move(-1)}><Undo2 /></button>
            <button disabled={cursor === steps.length - 1} aria-label="重做" title="重做 Ctrl+Shift+Z" onClick={() => move(1)}><Redo2 /></button>
            {active.length > 1 && <button onClick={remove}><Trash2 />删除 {active.length} 块</button>}
          </div>
          {!Object.keys(graph.nodes).length && <button className="first" onClick={() => showLibrary(true)}>
            <Plus />添加第一块拼图</button>}
          <span className="counter">{Object.keys(graph.nodes).length} 块拼图 · {edges.length} 条连线</span>
          {library && <Library catalog={catalog} add={add} close={() => showLibrary(false)} />}
          {runtime.result && <ResultPanel key={runtime.result.runId} result={runtime.result} name={resultName}
            busy={runtime.busy} onPage={runtime.page} onClose={runtime.close} />}
          {alert && <div role="alert" className="notice">{alert}<button aria-label="关闭提示"
            onClick={() => notice ? warn('') : runtime.close()}><X /></button></div>}
        </div>
        {id && block && <Inspector key={id} id={id} catalog={catalog} graph={graph} edges={edges}
          busy={runtime.busy} run={runtime.enabled ? target => { warn(''); void runtime.run(target) } : undefined}
          change={patch => apply({ ...graph, nodes: { ...graph.nodes, [id]: { ...block, ...patch } } })}
          close={() => select([])} remove={remove} wire={wire} />}
      </>}
    </main>
  </>
}
