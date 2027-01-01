import { useCanvasHistory } from './useCanvasHistory'
import { editingText, useCanvasClipboard } from './useCanvasClipboard'
import { useEffect, useMemo, useRef, useState } from 'react'
import { ReactFlowProvider, useReactFlow } from '@xyflow/react'
import { Boxes, Braces, Check, Group, Code2, CopyPlus, Eye, FileArchive, Folder, Play, Plus, Redo2, RotateCw, Trash2, TriangleAlert, Undo2, X } from 'lucide-react'
import { addPiece, copyPieces, pastePieces } from './selection'
import { detach, publish, removeDefinition, switchVersion } from './definitions'
import { canvasView } from './canvasView'
import { GroupSelectionError, groupPieces, parents, ungroup } from './groups'
import { CanvasPath, GroupInspector } from './Subcanvas'
import { ResultPanel } from './ResultPanel'
import { downloadBundle, projectName, useRuntime } from './runtime'
import { useDraft, useSaveDraft, type Draft } from './useDraft'
import { Board } from './Board'
import { BoardMenu, type MenuLocation } from './BoardMenu'
import { NoteButton, PieceNote } from './PieceNote'
import { WorkflowPanel, type Language } from './WorkflowPanel'
import { ObjectShelf, MirrorDetails } from './ObjectShelf'
import { displayGraph, mirrorEntry, mirrorKind, objectLabel, objectVersion } from './objectRefs'
import { Library } from './Library'
import { Inspector } from './Inspector'
import { title, type Start } from './starter'
import { connect, disconnect, links, removeBlocks,
  type Block, type Catalog, type Link, type Point, type Workflow } from './workflow'

export function App({ catalog }: { catalog: Catalog }) {
  const hasSklearn = Boolean(catalog['dataset.Sklearn@1'])
  const chosen = new URLSearchParams(location.search).get('template')
  const [start, setStart] = useState<Start>(chosen === 'empty' ? 'empty'
    : chosen === 'local' || !hasSklearn ? 'local' : 'sklearn')
  return <ReactFlowProvider key={start}>
    <OpenWorkspace catalog={catalog} start={start} switchTo={value => {
      const url = new URL(location.href)
      url.searchParams.set('template', value)
      history.replaceState(null, '', url)
      setStart(value)
    }} />
  </ReactFlowProvider>
}

type Props = { catalog: Catalog; start: Start; switchTo: (value: Start) => void }
function OpenWorkspace(props: Props) {
  const { draft, error, retry } = useDraft(props.catalog, props.start)
  if (draft) return <Workspace {...props} initial={draft} />
  return <div className="project-opening">
    <h2><Folder size={18} /> {projectName}</h2>
    {error ? <>
      <p role="alert">无法打开项目画布。{error}</p>
      <button onClick={retry}>重新打开</button>
      <Starts {...props} disabled={false} />
    </> : <p role="status">正在打开项目画布…</p>}
  </div>
}

function Starts({ start, switchTo, catalog, disabled }: Props & { disabled: boolean }) {
  return <select aria-label="工作流起点" disabled={disabled} value={start} onChange={e => switchTo(e.target.value as Start)}>
    {catalog['dataset.Sklearn@1'] && <option value="sklearn">sklearn 内置数据集</option>}
    <option value="local">本地表格</option><option value="empty">空白工作流</option>
  </select>
}

function Workspace({ catalog, start, switchTo, initial }: Props & { initial: Draft }) {
  const [editing, setEditing] = useState<Language>()
  const [library, showLibrary] = useState<boolean | Point | 'objects'>(false)
  const [menu, openMenu] = useState<MenuLocation>()
  const [note, showNote] = useState<{ id: string; creating?: boolean }>()
  const rename = useRef<HTMLInputElement>(null)
  const [notice, warn] = useState<string | GroupSelectionError>('')
  const board = useRef<HTMLDivElement>(null)
  const { screenToFlowPosition, fitView } = useReactFlow()
  const { graph, selected, select, navigate, scope, move, apply, canUndo, canRedo } = useCanvasHistory(initial.graph, catalog, warn)
  const draft = useSaveDraft(start, initial, graph)
  const runtime = useRuntime(start, graph)
  const display = useMemo(() => displayGraph(graph, runtime.objects), [graph, runtime.objects])
  const [packing, setPacking] = useState(false)
  const locked = Boolean(editing) || runtime.busy || packing
  const hasPanel = Boolean(runtime.result)
  const [previewRequest, requestPreview] = useState(0)
  function resultName(ref: string) {
    if (runtime.result?.objectId === ref) {
      const object = runtime.objects.find(item => item.id === ref)
      return object ? objectLabel(object) : '对象预览'
    }
    const [key, output] = ref.split('.')
    const source = display.nodes[key]
    const piece = catalog[source.type]
    const item = mirrorEntry(source, runtime.objects)
    return [title(source, piece), item && objectVersion(item), piece.outputLabels[output]].filter(Boolean).join(' · ')
  }
  function previewButton(key: string, name: string) {
    const node = graph.nodes[key]
    if (!runtime.enabled || !node) return null
    const cached = runtime.hasResult(key)
    const object = mirrorEntry(node, runtime.objects)
    const subject = object ? name + ' · ' + objectVersion(object) : name
    const label = cached || mirrorKind(node.type) || withExport.has(key) ? '预览' : '运行并预览'
    return <button className="piece-preview nodrag nopan" disabled={locked}
      title={label + '「' + subject + '」'} aria-label={label + ' ' + subject}
      onClick={event => {
        event.stopPropagation()
        warn('')
        select([key])
        requestPreview(value => value + 1)
        if (cached) runtime.inspectPiece(key)
        else if (object) void runtime.inspectObject(object)
        else if (mirrorKind(node.type)) warn('找不到镜像对应的对象，请在对象栏中核对版本。')
        else if (withExport.has(key)) warn('这条分支包含「导出文件」。预览不会写入文件，请查看导出前的表，或先点击「运行至此」。')
        else void runtime.run(key)
      }}>
      <span>{label}</span><Eye />
    </button>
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
  const groupWarning = notice instanceof GroupSelectionError ? notice : undefined
  const alert = notice instanceof GroupSelectionError ? notice.message : notice || runtime.error
  useEffect(() => {
    // 补选建议只适用于报错时的选区。
    warn(current => current instanceof GroupSelectionError ? '' : current)
  }, [selected])
  const missing = !notice && runtime.missing
  function missingNotice() {
    if (!missing) return null
    const { nodeId, details } = missing
    const { algorithm, stage, missingColumns, columnCount, hint, fold } = details
    const node = display.nodes[nodeId]
    const input = node?.inputs?.data
    const source = typeof input === 'string' && input.split('.')[0]
    const prep = source && graph.nodes[source]?.type === 'table.Prepare@1' ? source : undefined
    return <section role="alert" className="notice missing-notice">
      <header><TriangleAlert size={18} />
        <strong>{node ? title(node, catalog[node.type]) : nodeId} · {columnCount} 列有缺失值</strong>
        <button aria-label="关闭提示" onClick={runtime.close}><X /></button>
      </header>
      <p>{fold && `第 ${fold} 折 · `}{algorithm} 在{stage}时无法处理这些缺失值。</p>
      <ul>{missingColumns.map(({ name, count }) =>
        <li key={name}><b>{name}</b> 缺失 {count} 个</li>)}
        {columnCount > missingColumns.length && <li>另有 {columnCount - missingColumns.length} 列</li>}
      </ul>
      <p>{hint}</p>
      {node && <button onClick={() => { runtime.close(); locateObject(prep || nodeId) }}>
        {prep ? '去处理特征' : '定位拼图'}
      </button>}
    </section>
  }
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
  // 预览不能顺带写文件。导出拼图和依赖导出结果的分支只允许回看。
  const withExport = useMemo(() => {
    const ids = new Set(Object.keys(graph.nodes).filter(key => graph.nodes[key].type === 'table.Export@1'))
    for (const id of ids) {
      for (const { source, target } of edges) if (source === id) ids.add(target)
    }
    return ids
  }, [graph, edges])
  const view = useMemo(() => {
    const view = canvasView(display, catalog, edges, scope)
    for (const card of view.cards.values()) {
      if (!mirrorKind(card.type)) continue
      const item = mirrorEntry(display.nodes[card.id], runtime.objects)
      card.mirror = item ? '镜像 · ' + objectVersion(item) : '对象不可用'
      card.summary = card.mirror
    }
    return view
  }, [display, catalog, edges, scope, runtime.objects])
  const parent = useMemo(() => parents(graph), [graph])
  const path = useMemo(() => {
    const keys: string[] = []
    for (let key = scope; key; key = parent.get(key)) keys.unshift(key)
    return keys
  }, [scope, parent])
  const id = selected.length === 1 ? selected[0] : undefined
  const block = id && Object.hasOwn(graph.nodes, id) ? graph.nodes[id] : undefined
  const group = id && Object.hasOwn(graph.groups ?? {}, id) ? graph.groups![id] : undefined
  const noted = note && graph.nodes[note.id]

  function openCanvas(key: string | undefined, focus?: string) {
    showLibrary(false)
    openMenu(undefined)
    navigate(key, focus ? [focus] : [])
  }

  // 封装、解封或粘贴后，可见端口数量会变化。按目标画布的实际卡片大小预留位置。
  function measure(next: Workflow, level?: string) {
    return next === graph && level === scope ? view.cards : canvasView(next, catalog, links(next, catalog), level).cards
  }

  function locateObject(key: string) {
    openCanvas(parent.get(key), key)
    requestAnimationFrame(() => {
      void fitView({ nodes: [{ id: key }], maxZoom: 1.15, duration: 200 })
    })
  }

  function editDefinition(update: () => Workflow) {
    try { apply(update()) }
    catch (e) { warn((e as Error).message) }
  }

  function wrap() {
    try {
      const next = groupPieces(graph, selected, measure)
      apply(next.graph, [next.id])
    } catch (e) {
      if (!(e instanceof GroupSelectionError)) return warn((e as Error).message)
      warn(e)
      if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        board.current?.querySelector('.react-flow')?.animate(
          [0, -5, 4, -3, 2, 0].map(x => ({ translate: x + 'px' })), { duration: 250, easing: 'ease-out' })
      }
    }
  }

  function unwrap() {
    if (!id || !group) return
    try { apply(ungroup(graph, id, measure), group.members) }
    catch (e) { warn((e as Error).message) }
  }

  function remove() {
    if (!selected.length) return
    apply(removeBlocks(graph, selected), [])
  }

  function insert(fragment: Workflow, point?: Point) {
    try {
      const next = pastePieces(graph, fragment, point, scope, measure)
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
        if (document.querySelector('.panel-title :popover-open')) return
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
        select(view.ids)
      } else if (key === 'g' && (e.shiftKey ? group : selected.length > 1)) {
        e.preventDefault()
        if (!e.repeat) {
          if (e.shiftKey) unwrap()
          else wrap()
        }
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
    const rect = board.current!.getBoundingClientRect()
    const center = screenToFlowPosition({ x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 })
    try {
      const mirror = type.startsWith('mirror:')
      const item = mirror ? runtime.objects.find(entry => entry.id === type.slice(7)) : undefined
      if ((mirror && !item) || mirrorKind(type)) throw Error('请从当前工作流的对象栏选择一个版本。')
      const piece = item ? (item.kind === 'model' ? 'object.Model@1' : 'object.Data@1') : type
      const next = addPiece(graph, catalog, piece, center, block ? id : undefined, at, scope, measure)
      if (item) next.graph.nodes[next.id].params = { object_id: item.id }
      apply(next.graph, [next.id])
      showLibrary(false)
    } catch (e) { warn((e as Error).message) }
  }
  function changeMember(key: string, patch: Partial<Block>) {
    return apply({ ...graph, nodes: { ...graph.nodes, [key]: { ...graph.nodes[key], ...patch } } })
  }

  function wire(edge: Link, remove = false) {
    try { apply(remove ? disconnect(graph, edge) : connect(graph, catalog, edge)) }
    catch (e) { warn((e as Error).message) }
  }

  return <>
    <header className="header">
      <span className="brand"><img src="./mark.svg" alt="" />GML</span>
      <Folder size={17} />
      <Starts start={start} switchTo={switchTo} catalog={catalog} disabled={locked || draft.pending} />
      {projectName ? <span role="status" className="saved project-status" title={projectName}>
        {!draft.pending && <Check size={15} />}
        <b>{projectName}</b>
        {draft.status}
      </span> : <span className="saved">{draft.saved ? <><Check size={15} />画布已保存到此浏览器</> : '草稿未保存，请检查浏览器存储或拼图依赖'}</span>}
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
          apply(next)
          setEditing(undefined)
        }} /> : <>
        <div className="board" ref={board}>
          <Board key={scope ?? ''} catalog={catalog} graph={graph} view={view} selected={selected}
            inspect={runtime.inspectPiece} preview={(key, name) => <>
              {previewButton(key, name)}
              {note?.id !== key && !!graph.nodes[key]?.comments?.before?.length &&
                <NoteButton name={name} open={() => showNote({ id: key })} />}
            </>}
            enter={key => openCanvas(key)}
            openMenu={location => { showLibrary(false); openMenu(location) }}
            select={select} wire={wire} apply={apply} add={add} />
          {note && noted && view.ids.includes(note.id) && (note.creating || !!noted.comments?.before?.length) &&
            <PieceNote key={note.id} id={note.id} name={view.cards.get(note.id)!.name} comments={noted.comments}
              close={() => showNote(undefined)} save={comments => {
                if (!changeMember(note.id, { comments })) return false
                showNote(comments?.before?.length ? { id: note.id } : undefined)
                return true
              }} />}
          {menu && <BoardMenu location={menu} close={() => openMenu(undefined)}
            note={id && block ? {
              label: block.comments?.before?.length ? '查看便条' : '添加便条',
              action: () => showNote({ id, creating: !block.comments?.before?.length }),
            } : undefined}
            add={() => showLibrary(screenToFlowPosition(menu))}
            selectAll={() => select(view.ids)}
            group={selected.length > 1 ? wrap : undefined}
            enter={group ? () => openCanvas(id) : undefined} ungroup={group ? unwrap : undefined}
            copy={() => void clipboard.copy()} cut={() => void clipboard.copy(true)}
            paste={() => void clipboard.paste(screenToFlowPosition(menu))}
            duplicate={duplicate} remove={remove} disconnect={link => wire(link, true)}
            rename={id ? () => { rename.current?.focus(); rename.current?.select() } : undefined}
            run={id && block && runtime.enabled && !runtime.busy ? () => { warn(''); void runtime.run(id) } : undefined}
            undo={canUndo ? () => move(-1) : undefined} redo={canRedo ? () => move(1) : undefined} />}
          <div className="toolbar">
            <button className="primary" onClick={() => showLibrary(!library || library === 'objects')}><Plus />添加拼图</button>
            <button className="object-toggle" aria-label="对象栏" aria-pressed={library === 'objects'}
              title="从数据或已训练模型添加镜像" onClick={() => {
                if (library !== 'objects' && !runtime.busy) void runtime.refresh()
                showLibrary(library === 'objects' ? false : 'objects')
              }}><Boxes /><span>对象栏</span></button>
            <button disabled={!canUndo} aria-label="撤销" title="撤销 Ctrl+Z" onClick={() => move(-1)}><Undo2 /></button>
            <button disabled={!canRedo} aria-label="重做" title="重做 Ctrl+Shift+Z" onClick={() => move(1)}><Redo2 /></button>
            {selected.length > 0 && <button aria-label="创建副本" title="创建副本 Ctrl+D" onClick={duplicate}><CopyPlus /></button>}
            {selected.length > 1 && <button className="group-action" onClick={wrap}
              aria-label="封装为组合拼图" title="封装为组合拼图 Ctrl+G"><Group />封装为组合拼图</button>}
            {selected.length > 1 && <button onClick={remove}><Trash2 />删除 {selected.length} 块</button>}
            {scope && <CanvasPath graph={graph} path={path}
              back={level => openCanvas(path[level - 1], path[level])} />}
          </div>
          {!view.ids.length && <button className="first" onClick={() => showLibrary(true)}>
            <Plus />添加第一块拼图</button>}
          <span className="counter" role="status">
            {clipboard.status ? <strong>{clipboard.status} · </strong>
              : selected.length > 1 && <strong>已选 {selected.length} 块 · </strong>}
            {view.ids.length} 块拼图 · {view.wires.length} 条连线
          </span>
          {library === 'objects' ? <ObjectShelf objects={runtime.objects} busy={runtime.busy}
            inspect={runtime.inspectObject}
            enabled={runtime.enabled} error={runtime.objectError} rename={runtime.renameObject}
            add={add} close={() => showLibrary(false)} /> : library && <Library catalog={catalog} definitions={graph.definitions}
            remove={key => editDefinition(() => removeDefinition(graph, key))} close={() => showLibrary(false)}
            add={type => add(type, typeof library === 'object' ? library : undefined)} />}
          {runtime.result && <ResultPanel key={runtime.result.runId} workspace={start} graph={graph} result={runtime.result} name={resultName(runtime.result.target)}
            picker={runtime.result.targets.length > 1 ? <select className="result-picker" aria-label="查看拼图结果"
              value={runtime.result.target} disabled={runtime.busy} onChange={e => void runtime.view(e.target.value)}>
              {runtime.result.targets.map(ref => <option key={ref} value={ref}>{resultName(ref)} · {ref}</option>)}
            </select> : undefined}
            previewRequest={previewRequest} busy={runtime.busy} importance={runtime.importance}
            onSave={runtime.save} onPage={runtime.page} onClose={runtime.close} />}
          {draft.pending && draft.error ? <div role="alert" className="notice project-warning">
            <span>画布未保存。{draft.error} 可先导出 JSON 保留修改。</span>
            <button onClick={draft.retry}>重试保存</button>
          </div> : missing ? missingNotice() : alert && <div role="alert" className={groupWarning ? 'notice group-warning' : 'notice'}>
            {groupWarning && <TriangleAlert aria-hidden="true" size={17} />}
            <span>{alert}</span>
            {!!groupWarning?.missing.length && <button className="complete-selection"
              onClick={() => select([...selected, ...groupWarning.missing])}>补选</button>}
            <button aria-label="关闭提示"
            onClick={() => notice ? warn('') : runtime.close()}><X /></button></div>}
        </div>
        {id && group && <GroupInspector key={id} graph={graph} catalog={catalog} card={view.cards.get(id)!}
          publish={() => editDefinition(() => publish(graph, id, catalog))}
          switchVersion={version => editDefinition(() => switchVersion(graph, id, version, catalog))}
          detach={() => editDefinition(() => detach(graph, id))}
          rename={rename} enter={member => openCanvas(id, member)} ungroup={unwrap} close={() => select([])}
          busy={runtime.busy} workspace={runtime.enabled ? start : undefined} changeMember={changeMember}
          change={(patch, onError) => apply({ ...graph, groups: { ...graph.groups, [id]: { ...group, ...patch } } }, undefined, onError)} />}
        {id && block && <Inspector duplicate={duplicate}
          mirror={mirrorKind(block.type) ? <MirrorDetails graph={graph} id={id} objects={runtime.objects}
            choose={patch => changeMember(id, patch)} locate={locateObject} /> : undefined}
          select={key => {
            openCanvas(parent.get(key), key)
            requestAnimationFrame(() => document.getElementById('param-' + key + '-target')?.scrollIntoView({ block: 'center' }))
          }} key={id} id={id} workspace={start} catalog={catalog} graph={graph} view={view} rename={rename}
          busy={runtime.busy} run={runtime.enabled ? target => { warn(''); void runtime.run(target) } : undefined}
          change={patch => changeMember(id, patch)}
          close={() => select([])} remove={remove} wire={wire} />}
      </>}
    </main>
  </>
}
