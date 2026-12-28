import { Fragment, useLayoutEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowUpFromLine, Cable, ChevronRight, Layers3, LibraryBig, Unlink, Settings2, Ungroup, X } from 'lucide-react'
import { PieceIcon } from './PieceCard'
import type { Card } from './canvasView'
import { title, type Start } from './starter'
import { availableParameters, Parameters } from './Parameters'
import { parameterChoices, publishedFields } from './groupInterface'
import { InterfaceEditor } from './InterfaceEditor'
import type { Block, Catalog, Group, Workflow } from './workflow'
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
  change: (patch: Partial<Group>, onError?: (message: string) => void) => boolean
  changeMember: (id: string, patch: Partial<Block>) => void
  workspace?: Start
  busy: boolean
  enter: (selection?: string) => void
  publish: () => void
  switchVersion: (version: number) => void
  detach: () => void
  ungroup: () => void
  close: () => void
}

export function GroupInspector({ graph, catalog, card, rename, change, changeMember, workspace, busy, enter, publish, switchVersion, detach, ungroup, close }: Props) {
  const [editing, edit] = useState(false)
  const group = graph.groups![card.id]
  const { call } = group
  const definition = call && graph.definitions![call.definition]
  const choices = { ...card.choices!, params: parameterChoices(graph, catalog, card.id, availableParameters) }
  const fields = publishedFields(choices.params, group.interface)
  const models = card.outputs.filter(port =>
    graph.nodes[port.owner].type === 'table.Fit@1' && port.port === 'fitted')
  return <aside className="inspector" aria-label="组合拼图详情">
    <header className="panel-title">
      <PieceIcon type="group" />
      <input ref={rename} className="rename" aria-label="拼图名称" key={group.name}
        defaultValue={group.name} maxLength={40}
        onKeyDown={event => { if (event.key === 'Enter') event.currentTarget.blur() }}
        onBlur={event => {
          const name = event.currentTarget.value.trim()
          event.currentTarget.value = group.name
          if (name && name !== group.name) change({ name })
        }} />
      <button title="解除封装，保留内部拼图及连线" aria-label="解除封装" onClick={ungroup}><Ungroup /></button>
      <button aria-label="关闭详情" title="关闭详情" onClick={close}><X /></button>
    </header>
    <div className="panel-body group-body">
      <button className="enter-group" onClick={() => enter()}><Layers3 />进入子画布<ChevronRight /></button>
      {group.members.length > 0 && <button className="edit-interface" onClick={() => edit(true)}>
        <Settings2 />设置公开项<ChevronRight />
      </button>}
      {editing && <InterfaceEditor graph={graph} catalog={catalog} group={group} choices={choices}
        close={() => edit(false)} save={(settings, onError) => {
          const ref = group.modelOutput
          const modelOutput = ref && settings?.outputs?.[ref] === null ? undefined : ref
          return change({ interface: settings, modelOutput }, onError)
        }} />}
      {models.length > 0 && <label className="model-output">自定义模型出口
        <select aria-label="自定义模型出口" value={group.modelOutput ?? ''}
          onChange={e => change({ modelOutput: e.target.value || undefined })}>
          <option value="">不登记为自定义模型</option>
          {models.map(port => <option key={port.id} value={port.id}>
            {port.label}{models.length > 1 ? ' · ' + port.owner : ''}
          </option>)}
        </select>
      </label>}
      {call && definition ? <section className="definition">
        <div>
          <LibraryBig /><strong title={definition.name}>{definition.name}</strong>
          <button aria-label="解除关联" title="保留拼图和接线，解除与定义的关联" onClick={detach}><Unlink /></button>
        </div>
        <div>
          <select aria-label="定义版本" value={call.version} onChange={event => {
            const version = Number(event.target.value)
            if (window.confirm('切换到第 ' + version + ' 版会替换这次调用的内部拼图和参数，保留兼容的外部接线。继续吗？')) {
              switchVersion(version)
            }
          }}>
            {definition.versions.map((_, index) => <option key={index} value={index + 1}>
              第 {index + 1} 版{index + 1 === definition.versions.length ? '（最新）' : ''}
            </option>)}
          </select>
          <button onClick={publish} title="将当前步骤和参数保存为新版，其他调用保持原样">发布新版</button>
        </div>
        <p>修改只影响这次调用。发布后，新调用默认使用新版。</p>
      </section> : group.members.length > 0 && <button className="edit-interface"
        onClick={publish} title="把当前步骤和参数保存在此工作流中">
        <LibraryBig />保存到拼图库<ChevronRight />
      </button>}
      {fields.size > 0 && <>
        <h2>公开参数</h2>
        <div className="controls">
          {[...fields].map(([key, published]) => <Parameters key={key} id={key} graph={graph}
            piece={catalog[graph.nodes[key].type]} published={published} workspace={workspace}
            busy={busy} change={patch => changeMember(key, patch)} />)}
        </div>
      </>}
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
            <span>{ports.map(port => port.label).join('、')}</span><ChevronRight />
          </summary>
          {ports.map(port => <div className="out" key={port.id}>
            {port.label}<code>{port.owner}</code>
          </div>)}
        </details>
      })}
    </div>
  </aside>
}
