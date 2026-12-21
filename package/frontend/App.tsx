import { useCanvasHistory } from './useCanvasHistory'
import { editingText, useCanvasClipboard } from './useCanvasClipboard'
import { useEffect, useMemo, useRef, useState } from 'react'
import { ReactFlowProvider, useReactFlow } from '@xyflow/react'
import { Braces, Check, Code2, CopyPlus, FileArchive, Folder, Play, Plus, Redo2, RotateCw, Trash2, Undo2, X } from 'lucide-react'
import { copyPieces, pastePieces } from './selection'
import { ResultPanel } from './ResultPanel'
import { downloadBundle, useRuntime } from './runtime'
import { Board } from './Board'
import { BoardMenu, type MenuLocation } from './BoardMenu'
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
  const [library, showLibrary] = useState<boolean | Point>(false)
  const [menu, openMenu] = useState<MenuLocation>()
  const rename = useRef<HTMLInputElement>(null)
  const [notice, warn] = useState('')
  const board = useRef<HTMLDivElement>(null)
  const { screenToFlowPosition, fitView } = useReactFlow()
  const { graph, selected, select, move, apply, canUndo, canRedo } = useCanvasHistory(initial.graph, catalog, warn)
  const runtime = useRuntime(start, graph)
  const [packing, setPacking] = useState(false)
  const locked = Boolean(editing) || runtime.busy || packing
  const hasPanel = Boolean(runtime.result)
  function resultName(ref: string) {
    const [key, output] = ref.split('.')
    const source = graph.nodes[key]
    const piece = catalog[source.type]
    return [title(source, piece), piece.outputLabels[output]].filter(Boolean).join(' · ')
  }
  function runAll() {
    const exports = Object.values(graph.nodes).filter(node => node.type === 'table.Export@1')
    if (exports.length && !window.confirm(`全部运行会执行 ${exports.length} 块「导出文件」并写入 CSV。继续吗？`)) return
    warn('')
    void runtime.runAll()
  }
  async function exportBundle() {
    const custom = Object.values(graph.nodes).some(node => node.type.startsWith('custom.'))
    if (custom && !window.confirm('运行包将包含用到的自定义拼图源码，不附带数据文件或训练好的模型。确认导出吗？')) return
    warn('')
    setPacking(true)
    try {
      await downloadBundle(graph)
    } catch (e) {
      warn(e instanceof TypeError ? '下载中断，请重新导出运行包。' : (e as Error).message)
    } finally {
      setPacking(false)
    }
  }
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
  const id = selected.length === 1 ? selected[0] : undefined
  const block = id ? graph.nodes[id] : undefined

  useEffect(() => {
    if (!initial.writable) return
    try {
      localStorage.setItem(key(start), JSON.stringify(graph))
      setSaved(true)
    } catch { setSaved(false) }
  }, [start, graph, initial])

  function remove() {
    if (!selected.length) return
    apply(removeBlocks(graph, selected), [])
  }

  function insert(fragment: Workflow, point?: Point) {
    try {
      const next = pastePieces(graph, fragment, point)
      if (next.ids.length) apply(next.graph, next.ids)
    } catch (e) { warn((e as Error).message) }
  }

  function duplicate() {
    insert(copyPieces(graph, selected))
  }

  const clipboard = useCanvasClipboard({
    enabled: !editing && !library, graph, selected, catalog, insert, remove, warn,
  })

  useEffect(() => {
    if (editing) return
    function handle(e: KeyboardEvent) {
      if (e.defaultPrevented || e.isComposing || e.altKey) return
      if (e.key === 'Escape') {
        if (library) showLibrary(false)
        else if (notice) warn('')
        else if (!editingText(e)) select([])
        return
      }
      if (editingText(e) || library) return
      const key = (e.ctrlKey || e.metaKey) && e.key.toLowerCase()
      if (menu) {
        if (key || e.key === 'Delete') openMenu(undefined)
        if (e.key === 'Delete' && typeof menu.target === 'object') {
          e.preventDefault()
          wire(menu.target, true)
          return
        }
      }
      if (key === 'a') {
        e.preventDefault()
        select(Object.keys(graph.nodes))
      } else if (key === 'd' && selected.length && !e.shiftKey) {
        e.preventDefault()
        if (!e.repeat) duplicate()
      } else if (key === 'z' || key === 'y') {
        e.preventDefault()
        move(e.shiftKey || key === 'y' ? 1 : -1)
      } else if (e.key === 'Delete' && selected.length) {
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
    apply({ ...graph, layout: { ...graph.layout, [name]: point }, nodes: { ...graph.nodes, [name]: { type } } }, [name])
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
      {runtime.enabled && <button aria-label="Python" title="编辑 Python" disabled={locked} onClick={() => { showLibrary(false); setEditing('Python') }}>
        <Code2 />Python
      </button>}
      <button aria-label="JSON" title="编辑 JSON" disabled={locked} onClick={() => { showLibrary(false); setEditing('JSON') }}>
        <Braces />JSON
      </button>
      {runtime.enabled && <button aria-label="导出运行包"
        title={editing ? '请先应用草稿或返回画布' : '导出运行包（ZIP），不附带数据文件或训练好的模型'}
        disabled={locked || !Object.keys(graph.nodes).length} onClick={exportBundle}>
        <FileArchive />{packing ? '正在打包…' : '导出运行包'}
      </button>}
      {runtime.enabled && <button className="run-all" aria-label="全部运行" title="全部运行"
        disabled={locked || !Object.keys(graph.nodes).length} onClick={runAll}>
        <Play />{runtime.busy ? '请稍候…' : '全部运行'}
      </button>}
    </header>
    <main>
      {editing ? <WorkflowPanel language={editing} graph={graph} catalog={catalog} onClose={() => setEditing(undefined)}
        onApply={next => {
          apply(next, Object.keys(next.nodes).slice(0, 1))
          setEditing(undefined)
        }} /> : <>
        <div className="board" ref={board}>
          <Board catalog={catalog} graph={graph} links={edges} selected={selected}
            openMenu={location => { showLibrary(false); openMenu(location) }}
            select={select} wire={wire} apply={apply} add={add} />
          {menu && <BoardMenu location={menu} close={() => openMenu(undefined)}
            add={() => showLibrary(screenToFlowPosition(menu))}
            selectAll={() => select(Object.keys(graph.nodes))}
            copy={() => void clipboard.copy()} cut={() => void clipboard.copy(true)}
            paste={() => void clipboard.paste(screenToFlowPosition(menu))}
            duplicate={duplicate} remove={remove} disconnect={link => wire(link, true)}
            rename={id ? () => { rename.current?.focus(); rename.current?.select() } : undefined}
            run={id && runtime.enabled && !runtime.busy ? () => { warn(''); void runtime.run(id) } : undefined}
            undo={canUndo ? () => move(-1) : undefined} redo={canRedo ? () => move(1) : undefined} />}
          <div className="toolbar">
            <button className="primary" onClick={() => showLibrary(!library)}><Plus />添加拼图</button>
            <button disabled={!canUndo} aria-label="撤销" title="撤销 Ctrl+Z" onClick={() => move(-1)}><Undo2 /></button>
            <button disabled={!canRedo} aria-label="重做" title="重做 Ctrl+Shift+Z" onClick={() => move(1)}><Redo2 /></button>
            {selected.length > 0 && <button aria-label="创建副本" title="创建副本 Ctrl+D" onClick={duplicate}><CopyPlus /></button>}
            {selected.length > 1 && <button onClick={remove}><Trash2 />删除 {selected.length} 块</button>}
          </div>
          {!Object.keys(graph.nodes).length && <button className="first" onClick={() => showLibrary(true)}>
            <Plus />添加第一块拼图</button>}
          <span className="counter" role="status">
            {clipboard.status ? <strong>{clipboard.status} · </strong>
              : selected.length > 1 && <strong>已选 {selected.length} 块 · </strong>}
            {Object.keys(graph.nodes).length} 块拼图 · {edges.length} 条连线
          </span>
          {library && <Library catalog={catalog} close={() => showLibrary(false)}
            add={type => add(type, typeof library === 'object' ? library : undefined)} />}
          {runtime.result && <ResultPanel key={runtime.result.runId} graph={graph} result={runtime.result} name={resultName(runtime.result.target)}
            picker={runtime.result.targets.length > 1 ? <select className="result-picker" aria-label="查看拼图结果"
              value={runtime.result.target} disabled={runtime.busy} onChange={e => void runtime.view(e.target.value)}>
              {runtime.result.targets.map(ref => <option key={ref} value={ref}>{resultName(ref)} · {ref}</option>)}
            </select> : undefined}
            busy={runtime.busy} onSave={runtime.save} onPage={runtime.page} onClose={runtime.close} />}
          {alert && <div role="alert" className="notice">{alert}<button aria-label="关闭提示"
            onClick={() => notice ? warn('') : runtime.close()}><X /></button></div>}
        </div>
        {id && block && <Inspector key={id} id={id} workspace={start} catalog={catalog} graph={graph} edges={edges} rename={rename}
          busy={runtime.busy} run={runtime.enabled ? target => { warn(''); void runtime.run(target) } : undefined}
          change={patch => apply({ ...graph, nodes: { ...graph.nodes, [id]: { ...block, ...patch } } })}
          close={() => select([])} remove={remove} wire={wire} />}
      </>}
    </main>
  </>
}
