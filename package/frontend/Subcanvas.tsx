import { Fragment, useLayoutEffect, useRef } from 'react'
import { ArrowLeft, ArrowUpFromLine, Cable, ChevronRight, Layers3, Ungroup, X } from 'lucide-react'
import { PieceIcon } from './PieceCard'
import type { Card } from './canvasView'
import { title } from './starter'
import type { Catalog, Workflow } from './workflow'
import './subcanvas.css'

type PathProps = {
  graph: Workflow
  path: string[]
  back: (level: number) => void
}

export function CanvasPath({ graph, path, back }: PathProps) {
  const trail = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    if (trail.current) trail.current.scrollLeft = trail.current.scrollWidth
  }, [path])
  return <nav className="canvas-path" aria-label="画布路径">
    <button aria-label="返回上层" title="返回上层" onClick={() => back(path.length - 1)}><ArrowLeft /></button>
    <div ref={trail}>
      <button onClick={() => back(0)}>主画布</button>
      {path.map((key, index) => {
        const name = graph.groups![key].name
        return <Fragment key={key}>
          <ChevronRight size={14} />
          {index < path.length - 1
            ? <button title={name} onClick={() => back(index + 1)}>{name}</button>
            : <span title={name} aria-current="page">{name}</span>}
        </Fragment>
      })}
    </div>
  </nav>
}

type Props = {
  graph: Workflow
  catalog: Catalog
  card: Card
  rename: React.Ref<HTMLInputElement>
  changeName: (name: string) => void
  enter: (selection?: string) => void
  ungroup: () => void
  close: () => void
}

export function GroupInspector({ graph, catalog, card, rename, changeName, enter, ungroup, close }: Props) {
  const group = graph.groups![card.id]
  return <aside className="inspector" aria-label="组合拼图详情">
    <header className="panel-title">
      <PieceIcon type="group" />
      <input ref={rename} className="rename" aria-label="拼图名称" key={group.name}
        defaultValue={group.name} maxLength={40}
        onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur() }}
        onBlur={event => {
          const name = event.currentTarget.value.trim()
          event.currentTarget.value = group.name
          if (name && name !== group.name) changeName(name)
        }} />
      <button title="解除封装，保留内部拼图及连线" aria-label="解除封装" onClick={ungroup}><Ungroup /></button>
      <button aria-label="关闭详情" title="关闭详情" onClick={close}><X /></button>
    </header>
    <div className="panel-body group-body">
      <button className="enter-group" onClick={() => enter()}><Layers3 />进入子画布<ChevronRight /></button>
      {!group.members.length
        ? <p className="group-empty">添加内部拼图后，这里会显示可连接的端口。</p>
        : <h2>内部拼图 <small>{group.members.length}</small></h2>}
      {group.members.map(key => {
        const block = Object.hasOwn(graph.nodes, key) ? graph.nodes[key] : undefined
        const name = block ? title(block, catalog[block.type]) : graph.groups![key].name
        return <button className="group-member" key={key} title={name + ' · ' + key} onClick={() => enter(key)}>
          <PieceIcon type={block?.type ?? 'group'} /><span>{name}</span><ChevronRight />
        </button>
      })}
      {(['inputs', 'outputs'] as const).map(direction => {
        const ports = card[direction]
        if (!ports.length) return null
        return <details className="fold" key={direction}>
          <summary>{direction === 'inputs' ? <><Cable />输入</> : <><ArrowUpFromLine />输出</>}
            <span>{ports.length}</span><ChevronRight />
          </summary>
          {ports.map(port => <div className="out" key={port.id}>
            {port.label}<code>{port.owner}</code>
          </div>)}
        </details>
      })}
    </div>
  </aside>
}
