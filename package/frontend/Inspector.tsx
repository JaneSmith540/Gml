import { Trash2, X, Ellipsis, Info, CopyPlus, Cable, ArrowUpFromLine, ChevronRight } from 'lucide-react'
import './sidebar.css'
import { canConnect, connectionWarning } from './ports'
import { slots, title, type Start } from './starter'
import { Parameters } from './Parameters'
import { ModelSource } from './ModelSource'
import { PieceIcon } from './PieceCard'
import { RunControls } from './RunControls'
import type { CanvasView } from './canvasView'
import type { Block, Catalog, Link, Workflow } from './workflow'

type Props = {
  mirror?: React.ReactNode
  duplicate: () => void
  select: (id: string) => void
  workspace: Start
  rename: React.Ref<HTMLInputElement>
  catalog: Catalog
  graph: Workflow
  id: string
  view: CanvasView
  change: (patch: Partial<Block>) => void
  wire: (link: Link, remove?: boolean) => void
  close: () => void
  remove: () => void
  busy: boolean
  run?: (target: string) => void
}

export function Inspector({ mirror, duplicate, select, workspace, catalog, graph, id, view, change, wire, close, remove, busy, run, rename }: Props) {
  const block = graph.nodes[id]
  const piece = catalog[block.type]
  const inputs = slots(block, piece)
  const needsValidation = block.type === 'table.FeatureImportance@1' && block.params?.method === 'permutation'
  const outputs = Object.entries(piece.outputLabels)
  const connections = inputs.map(({ key, index, ...input }) => {
    const wire = view.connections.find(({ link }) => link.target === id && link.input === key && link.index === index)
    const active = wire?.link
    const source = active && catalog[graph.nodes[active.source].type]
    const card = wire && view.cards.get(wire.source)
    const name = card?.name
    const warning = active && source && connectionWarning(source.contract, active.output, piece.contract, key)
    const optional = piece.optionalInputs.includes(key) && !(needsValidation && key === 'data')
    const required = !optional && (index === undefined || index < piece.multipleInputs[key])
    const missing = !active && required
    const hint = card && name + ' · ' + view.rawOutputs.get(card.id)?.find(port => port.id === wire?.sourceHandle)?.label
    return { ...input, key, index, active, name, optional, missing, warning, hint }
  })
  const names = [...new Set(connections.map(input => input.name).filter(Boolean))]
  const needsInput = connections.some(input => input.missing || input.warning)
  const multiple = Object.keys(piece.multipleInputs).length > 0
  const description = piece.description + '\n' + id + ' · ' + block.type
  return <aside className="inspector" aria-label="拼图详情">
    <header className="panel-title">
      <PieceIcon type={block.type} />
      <input ref={rename} className="rename" aria-label="拼图名称" key={block.name ?? ''}
        defaultValue={block.name} placeholder={view.cards.get(id)?.name ?? title(block, piece)} maxLength={40}
        onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur() }}
        onBlur={e => {
          const name = e.target.value.trim() || undefined
          if (name !== block.name) change({ name })
        }} />
      <button title={description} aria-label="拼图说明" popoverTarget="piece-help"><Info /></button>
      <div popover="auto" id="piece-help">{piece.description}<code>{id} · {block.type}</code></div>
      <button title="更多操作" aria-label="更多操作" popoverTarget="piece-actions"><Ellipsis /></button>
      <div id="piece-actions" popover="auto">
        <button onClick={duplicate}><CopyPlus />创建副本</button>
        <button onClick={remove}><Trash2 />删除拼图</button>
      </div>
      <button onClick={close} aria-label="关闭详情" title="关闭详情"><X /></button>
    </header>
    <div className="panel-body">
      {connections.length > 0 && <details className="fold incoming" open={needsInput || multiple}>
        <summary><Cable />输入
          <span className={needsInput ? 'missing' : undefined}>{needsInput ? '检查连接' : names.join('、') || '未连接'}</span>
          <ChevronRight />
        </summary>
        {connections.map(({ key, slot, label, index, active, optional, missing, warning, hint }) =>
          <div className="field" key={slot}>
            <label htmlFor={'port-' + slot}>{label}{optional && '（可选）'}</label>
            <select id={'port-' + slot} value={active ? active.source + '.' + active.output : ''}
              title={hint}
              onChange={e => {
                const [source, output] = e.target.value.split('.')
                if (source) wire({ source, output, target: id, input: key, index })
                else if (active) wire(active, true)
              }}>
              <option value="">{active ? '断开连线' : '选择输入拼图…'}</option>
              {[...view.cards.values()].filter(card => card.id !== id).map(card =>
                view.rawOutputs.get(card.id)?.map(({ owner, port, label }) => {
                  // 跨层的原有输入可以断开。更换上游时回到上层连接组合拼图。
                  if (card.boundary && (owner !== active?.source || port !== active.output)) return null
                  const src = catalog[graph.nodes[owner].type]
                  if (!canConnect(src.contract, port, piece.contract, key)) return null
                  const ref = owner + '.' + port
                  return <option key={ref} value={ref}>{card.name} · {label} ({owner})</option>
                }))}
            </select>
            {missing && <small role="status">{needsValidation && key === 'data'
              ? '请接入含目标列的原始验证表，例如「划分数据」的第二张切片。' : '请连接上游拼图'}</small>}
            {warning && <small role="status" className="warning">{warning}</small>}
          </div>)}
      </details>}
      {mirror ?? (Object.keys(piece.params).length > 0 && <div className="controls">
        <Parameters select={select} id={id} graph={graph} piece={piece} change={change}
          workspace={run ? workspace : undefined} busy={busy}
          modelSource={block.type === 'table.Fit@1' && typeof block.inputs?.definition === 'string' &&
            <ModelSource id={block.inputs.definition.split('.')[0]} graph={graph} catalog={catalog}
              training={block} select={select} />} />
      </div>)}
      <details className="fold outgoing">
        <summary><ArrowUpFromLine />输出<span>{outputs.map(([, label]) => label).join('、')}</span><ChevronRight /></summary>
        {outputs.map(([key, label]) => <div className="out" key={key}>{label}<code>{key === 'output' ? id : id + '.' + key}</code></div>)}
      </details>
    </div>
    {run && <RunControls key={block.type} id={id} piece={piece} busy={busy} run={run} />}
  </aside>
}
