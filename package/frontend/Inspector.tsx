import { Trash2, X } from 'lucide-react'
import { canConnect, connectionWarning } from './ports'
import { slots, title, type Start } from './starter'
import { Parameters } from './Parameters'
import { PieceIcon } from './PieceCard'
import { RunControls } from './RunControls'
import type { Block, Catalog, Link, Workflow } from './workflow'

type Props = {
  select: (id: string) => void
  workspace: Start
  rename: React.Ref<HTMLInputElement>
  catalog: Catalog
  graph: Workflow
  id: string
  edges: Link[]
  change: (patch: Partial<Block>) => void
  wire: (link: Link, remove?: boolean) => void
  close: () => void
  remove: () => void
  busy: boolean
  run?: (target: string) => void
}

export function Inspector({ select, workspace, catalog, graph, id, edges, change, wire, close, remove, busy, run, rename }: Props) {
  const block = graph.nodes[id]
  const piece = catalog[block.type]
  const inputs = slots(block, piece)
  return <aside className="inspector" aria-label="拼图详情">
    <div className="row"><strong>拼图详情</strong><button onClick={close} aria-label="关闭详情"><X /></button></div>
    <section>
      <div className="piece-head"><PieceIcon type={block.type} />
        <input ref={rename} className="rename" aria-label="拼图名称" key={block.name ?? ''}
          defaultValue={block.name} placeholder={title(block, piece)} maxLength={40}
          onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur() }}
          onBlur={e => {
            const name = e.target.value.trim() || undefined
            if (name !== block.name) change({ name })
          }} />
      </div>
      <code>{id} · {block.type}</code><p>{piece.description}</p>
      {run && <RunControls key={block.type} id={id} piece={piece} busy={busy} run={run} />}
    </section>
    {inputs.length > 0 && <section><h2>输入拼图</h2>
      {inputs.map(({ key, slot, label, index }) => {
        const active = edges.find(e => e.target === id && e.input === key && e.index === index)
        const warning = active && connectionWarning(
          catalog[graph.nodes[active.source].type].contract, active.output, piece.contract, key)
        return <div className="field" key={slot}>
          <label htmlFor={'port-' + slot}>{label}{piece.optionalInputs.includes(key) && '（可选）'}</label>
          <select id={'port-' + slot} value={active ? active.source + '.' + active.output : ''}
            onChange={e => {
              const [source, output] = e.target.value.split('.')
              if (source) wire({ source, output, target: id, input: key, index })
              else if (active) wire(active, true)
            }}>
            <option value="">{active ? '断开连线' : '选择输入拼图…'}</option>
            {Object.entries(graph.nodes).filter(([other]) => other !== id).map(([other, from]) => {
              const src = catalog[from.type]
              return Object.entries(src.outputLabels).map(([output, text]) =>
                canConnect(src.contract, output, piece.contract, key) &&
                  <option key={other + '.' + output} value={other + '.' + output}>
                    {title(from, src)} · {text} ({other})
                  </option>)
            })}
          </select>
          {warning && <small role="status" style={{ color: '#f4c273' }}>{warning}</small>}
        </div>
      })}
    </section>}
    {Object.keys(piece.params).length > 0 && <section><h2>参数设置</h2>
      <Parameters select={select} id={id} graph={graph} piece={piece} change={change}
        workspace={run ? workspace : undefined} busy={busy} />
    </section>}
    <section><h2>输出</h2>
      {Object.entries(piece.outputLabels).map(([key, label]) =>
        <div className="out" key={key}>{label}<code>{key === 'output' ? id : id + '.' + key}</code></div>)}
    </section>
    <button className="delete" onClick={remove}><Trash2 size={15} />删除拼图</button>
  </aside>
}
