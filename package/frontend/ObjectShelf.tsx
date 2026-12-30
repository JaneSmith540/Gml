import { useState } from 'react'
import { projectName } from './runtime'
import { Boxes, BrainCircuit, Check, Database, GripVertical, LocateFixed, Pencil, Plus, Search, X } from 'lucide-react'
import { mirrorEntry, mirrorKind, objectFamilies, objectLabel, objectVersion, type ObjectEntry } from './objectRefs'
import type { Block, Workflow } from './workflow'
import './objects.css'

type Props = {
  objects: ObjectEntry[]
  inspect: (item: ObjectEntry) => void
  busy: boolean
  enabled: boolean
  error?: string
  rename: (id: string, name: string) => Promise<void>
  add: (type: string) => void
  close: () => void
}

function summary(entry: ObjectEntry) {
  return entry.kind === 'model' ? entry.algorithm : entry.rows + ' 行 × ' + entry.columns + ' 列'
}

export function ObjectShelf({ objects, inspect, busy, enabled, error, rename, add, close }: Props) {
  const [kind, choose] = useState<ObjectEntry['kind']>('data')
  const [query, search] = useState('')
  const [selected, select] = useState<string>()
  const [editing, edit] = useState<string>()
  const [message, warn] = useState('')
  const families = objectFamilies(objects, kind, query)
  const categories = kind === 'data' ? ['数据表'] : ['内置模型', '自定义模型']
  const model = kind === 'model'
  function begin(id: string) {
    // 单击版本会异步读取预览。允许紧接着按 F2，等读取完成再提交改名。
    select(id)
    warn('')
    edit(id)
  }
  function row(item: ObjectEntry, family: boolean) {
    const id = family ? item.family : item.id
    const name = family ? item.name : item.alias ?? 'v' + item.version
    const label = family ? name : objectLabel(item)
    const type = 'mirror:' + item.id
    if (editing === id) return <form key={id} onSubmit={async event => {
      event.preventDefault()
      const value = String(new FormData(event.currentTarget).get('name')).trim()
      if (!value) return warn('请输入名称。')
      try {
        if (value !== name) await rename(id, value)
        edit(undefined)
        warn('')
      } catch (e) { warn((e as Error).message) }
    }}>
      <input autoFocus readOnly={busy} aria-label="对象名称" name="name" defaultValue={name} maxLength={40}
        onFocus={event => event.target.select()} />
      <button aria-label="保存名称" disabled={busy}><Check /></button>
      <button aria-label="取消改名" type="button" onClick={() => { edit(undefined); warn('') }}><X /></button>
      {message && <small role="alert">{message}</small>}
    </form>
    return <div key={id} className={'object-row ' + (family ? 'family' : 'version')}>
      <button aria-label={label} aria-pressed={id === selected}
        title={family ? name + ' · 按 F2 改名' : label + ' · ' + item.output + ' · 拖到画布'}
        draggable={!family} onDragStart={event => {
          event.dataTransfer.setData('application/gml-piece', type)
          event.dataTransfer.effectAllowed = 'copy'
        }}
        onClick={() => {
          select(id)
          if (!family && !busy) inspect(item)
        }} onDoubleClick={() => family ? begin(id) : add(type)}
        onKeyDown={event => {
          if (event.key === 'F2') {
            event.preventDefault()
            begin(id)
          }
        }}>
        {family ? model ? <BrainCircuit /> : <Database /> : <GripVertical />}
        <span>{family ? item.name : objectVersion(item)}</span>
        <small>{family ? item.source : summary(item)}</small>
      </button>
      {id === selected && <button title="重命名 F2" aria-label={'重命名 ' + label}
        disabled={busy} onClick={() => begin(id)}><Pencil /></button>}
      {!family && <button title="添加镜像拼图" aria-label={'添加镜像 ' + label} onClick={() => add(type)}><Plus /></button>}
    </div>
  }
  return <aside className="library object-shelf" aria-label="对象栏"
    onKeyDown={event => {
      if (event.key === 'Escape' && editing) {
        event.preventDefault()
        edit(undefined)
        warn('')
      }
    }}>
    <div className="row"><Boxes size={17} /><strong>对象栏</strong>
      <button onClick={close} aria-label="关闭对象栏"><X /></button>
    </div>
    <div className="object-tabs">
      {(['data', 'model'] as const).map(key => {
        const name = key === 'data' ? '数据对象' : '模型对象'
        return <button key={key} aria-label={name} aria-pressed={kind === key} onClick={() => {
          choose(key)
          search('')
          select(undefined)
          edit(undefined)
        }}>{name}<small>{new Set(objects.filter(item => item.kind === key).map(item => item.family)).size}</small></button>
      })}
    </div>
    <label className="search"><Search size={16} />
      <input aria-label="搜索对象" placeholder={model ? '搜索模型、版本或算法' : '搜索数据表或版本'}
        value={query} onChange={event => search(event.target.value)} />
    </label>
    <div className="object-list">
      {error ? <p role="alert">{error}</p> : !enabled ? <p>启动本机工作台并运行拼图后，可以在这里添加镜像。</p>
        : !families.length ? <p>{query ? '没有匹配的对象。' : model
          ? '请先训练模型。组合拼图还需指定「自定义模型出口」。' : '请先运行数据源或处理表格的拼图。'}</p>
        : categories.map((category, index) => {
          const items = families.filter(([entry]) => !model || Boolean(entry.custom) === Boolean(index))
          if (!items.length) return null
          return <div key={category}>
            <h2>{category}</h2>
            {items.map(versions => <article key={versions[0].family}>
              {row(versions[0], true)}
              {versions.map(entry => row(entry, false))}
            </article>)}
          </div>
        })}
    </div>
    <footer>单击版本预览 · 拖出添加镜像 · F2 改名<br />
      {projectName ? <>对象保存在项目「{projectName}」中。</> : '重启内核会保留对象，停止工作台服务会清空。'}
    </footer>
  </aside>
}

export function MirrorDetails({ graph, id, objects, choose, locate }: {
  graph: Workflow, id: string, objects: ObjectEntry[], choose: (patch: Partial<Block>) => void, locate: (source: string) => void
}) {
  const block = graph.nodes[id]
  const current = mirrorEntry(block, objects)
  const entries = objects.filter(item => current ? item.family === current.family : item.kind === mirrorKind(block.type))
  const source = current && (Object.hasOwn(graph.nodes, current.source) || Object.hasOwn(graph.groups ?? {}, current.source))
  return <div className="mirror-detail">
    {current ? <>
      <h2>{current.kind === 'data' ? '数据镜像' : current.custom ? '自定义模型镜像' : '内置模型镜像'}</h2>
      <p>{current.name} · {summary(current)}</p>
      {current.definitionVersion && <p>组合定义第 {current.definitionVersion} 版</p>}
    </> : <p role="alert">找不到原对象。请切回原工作区，或在来源拼图上点击「运行至此」，再手动选择新对象。</p>}
    <label>{current ? '引用版本' : '重新选择对象'}
      <select aria-label={current ? '引用版本' : '重新选择对象'} value={current?.id ?? ''} disabled={!entries.length} onChange={event => {
        if (event.target.value) choose({ params: { object_id: event.target.value } })
      }}>
        {!current && <option value="">选择可用对象…</option>}
        {entries.map(entry => <option key={entry.id} value={entry.id}>
          {current ? objectVersion(entry) : objectLabel(entry)}
        </option>)}
      </select>
    </label>
    {current && <button aria-label="定位来源" disabled={!source} onClick={() => locate(current.source)}>
      <LocateFixed />{source ? '定位来源' : '来源已移除'}<code>{current.source}</code>
    </button>}
    <p>切换只影响这块镜像及其下游。删除镜像会保留原对象。</p>
  </div>
}
