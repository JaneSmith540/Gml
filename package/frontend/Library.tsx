import { lazy, Suspense, useState } from 'react'
import { Puzzle, Search, Trash2, X } from 'lucide-react'
import type { Catalog, Definition, Workflow } from './workflow'
import { mirrorKind } from './objectRefs'
import { PieceIcon } from './PieceCard'

const PieceDesigner = lazy(() => import('./PieceDesigner').then(module => ({ default: module.PieceDesigner })))

function SavedGroup({ id, definition, add, remove }: {
  id: string, definition: Definition, add: (type: string) => void, remove: (id: string) => void
}) {
  const { name, versions } = definition
  const [version, choose] = useState(versions.length)
  const type = 'definition:' + id + ':' + version
  return <div className="saved-group">
    <button title={name + ' · 点击或拖到画布上新建调用'} aria-label={name} draggable onClick={() => add(type)}
      onDragStart={event => {
        event.dataTransfer.setData('application/gml-piece', type)
        event.dataTransfer.effectAllowed = 'copy'
      }}>
      <PieceIcon type="group" /><span>{name}</span>
    </button>
    {versions.length > 1
      ? <select aria-label={name + '的版本'} value={version} onChange={e => choose(Number(e.target.value))}>
        {versions.map((_, index) => <option key={index} value={index + 1}>第 {index + 1} 版</option>)}
      </select> : <small>第 1 版</small>}
    <button aria-label={'移除定义「' + name + '」'} title="从拼图库移除未使用的定义" onClick={() => {
      if (window.confirm('从本工作流的拼图库中移除「' + name + '」的全部定义版本吗？')) remove(id)
    }}><Trash2 size={15} /></button>
  </div>
}

export function Library({ catalog, definitions, add, remove, close }: {
  definitions: Workflow['definitions'], remove: (id: string) => void
  catalog: Catalog, add: (type: string) => void, close: () => void
}) {
  const [design, setDesign] = useState(false)
  const [query, search] = useState('')
  const text = query.toLowerCase().trim()
  const matches = Object.entries(definitions ?? {}).filter(([, entry]) =>
    ('我的组合 ' + entry.name).toLowerCase().includes(text))
  // 组合拼图只记录画布层级，不注册为内核中的计算步骤。
  // 旧工作流仍可加载列概览，新画布从结果栏查看和保存。
  const entries = Object.entries({
    group: { label: '组合拼图', category: '画布', description: '双击进入子画布（画中画），添加并封装拼图。' },
    ...catalog,
  }).filter(([type, piece]) => !mirrorKind(type) && type !== 'table.Profile@1' &&
    [type, piece.label, piece.category, piece.description,
      ...Object.values(catalog[type]?.params.method?.optionLabels ?? {})].join(' ').toLowerCase().includes(text))
  return <aside className="library" aria-label="拼图库">
    <div className="row"><strong>拼图库</strong>
      <button onClick={close} aria-label="关闭拼图库"><X /></button>
    </div>
    <label className="search"><Search size={16} />
      <input autoFocus placeholder="搜索拼图或功能" value={query} onChange={e => search(e.target.value)} />
    </label>
    <button style={{ margin: '0 14px 10px', width: 'calc(100% - 28px)', color: 'var(--accent)' }}
      onClick={() => setDesign(true)}><Puzzle size={16} />自定义拼图</button>
    {design && <Suspense fallback={<p>正在打开拼图编辑器…</p>}>
      <PieceDesigner onClose={() => setDesign(false)} />
    </Suspense>}
    {matches.length > 0 && <section>
      <h2>我的组合</h2>
      {matches.map(([id, definition]) => <SavedGroup key={id + ':' + definition.versions.length} id={id} definition={definition} add={add} remove={remove} />)}
    </section>}
    {!entries.length && !matches.length && <p>未找到匹配的拼图</p>}
    {Array.from(new Set(entries.map(([, piece]) => piece.category))).map(category =>
      <section key={category}><h2>{category}</h2>
        {entries.filter(([, piece]) => piece.category === category).map(([type, piece]) =>
          <button key={type} title={piece.description} draggable onClick={() => add(type)} onDragStart={e => {
            e.dataTransfer.setData('application/gml-piece', type)
            e.dataTransfer.effectAllowed = 'copy'
          }}>
            <PieceIcon type={type} />
            <span>{piece.label}</span>
          </button>)}
      </section>)}
  </aside>
}
