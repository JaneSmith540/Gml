import { Check, ChevronDown, Search, X } from 'lucide-react'
import { useRef, useState } from 'react'
import type { Param } from './workflow.ts'
import type { Fields } from './modelFields'
import './algorithm-picker.css'

export type Estimator = {
  task: 'classification' | 'regression'
  group: string
  aliases: string[]
  maxDepth: boolean
  fields: Fields
}

type Props = Param & {
  id: string
  value: string
  task: string
  estimators: Record<string, Estimator>
  save: (value: string) => void
}

const tasks = { classification: '分类', regression: '回归' }
// 同一页面的训练拼图共享最近使用记录，不写进工作流。
let recent: string[] = []

function normalize(text: string) {
  return text.toLowerCase().replace(/[\s_-]/g, '')
}

function Choices({ id, value, task, estimators, options, optionLabels, save }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [filter, setFilter] = useState(task)
  const [family, setFamily] = useState('')
  const [query, setQuery] = useState('')
  const [index, highlight] = useState<number>()
  const label = (key: string) => optionLabels?.[key] ?? key
  const needle = normalize(query)
  const available = (options ?? []).filter(key =>
    !estimators[key] || filter === 'auto' || filter === estimators[key].task)
  const families = new Map<string, string[]>()
  for (const key of available) {
    const group = estimators[key]?.group
    if (!group) continue
    const items = families.get(group) ?? []
    items.push(key)
    families.set(group, items)
  }
  const categories = [...families].sort((a, b) => b[1].length - a[1].length)
  const groups = new Map<string, string[]>()
  if (needle) {
    // 搜索覆盖全部类别，完整的类名、中文名和缩写优先。
    const exact: string[] = [], others: string[] = []
    const words = query.trim().split(/\s+/).map(normalize)
    for (const key of available) {
      const model = estimators[key]
      const names = [key, label(key), ...(model?.aliases ?? [])].map(normalize)
      const terms = [...names, model?.group, model && tasks[model.task]].join(' ')
      if (names.includes(needle)) exact.push(key)
      else if (terms.includes(needle) || words.every(word => terms.includes(word))) others.push(key)
    }
    groups.set('搜索结果', [...exact, ...others])
  } else if (family) {
    groups.set(family, families.get(family) ?? [])
  } else {
    groups.set('最近使用', recent.filter(key => available.includes(key)))
    groups.set('常用', available.filter(key => !estimators[key]))
    for (const [name, keys] of categories) groups.set(name, keys.filter(key => !recent.includes(key)))
  }
  const keys = [...groups.values()].flat()
  const cursor = index ?? Math.max(0, keys.indexOf(value))
  const active = keys[cursor]

  function browse(group = '', text = '') {
    setQuery(text)
    setFamily(group)
    highlight(group || text ? 0 : undefined)
    input.current?.focus()
  }

  return <>
    <div className="algorithm-header">
      <strong>选择算法</strong>
      {task === 'auto' ? <div className="algorithm-tasks">
        {Object.entries({ auto: '全部', ...tasks }).map(([key, text]) =>
          <button key={key} aria-pressed={filter === key} onClick={() => { setFilter(key); browse('', query) }}>{text}</button>)}
      </div> : <small>{task === 'classification' ? '分类任务' : '回归任务'}</small>}
      <button aria-label="关闭算法选择" popoverTarget={id + '-menu'} popoverTargetAction="hide"><X /></button>
    </div>
    <div className="algorithm-search">
      <Search aria-hidden="true" />
      <input autoFocus ref={input} role="combobox" aria-label="搜索算法" autoComplete="off" spellCheck={false}
        placeholder="搜索算法，例如随机森林、SVM、knn" value={query}
        aria-expanded="true" aria-autocomplete="list" aria-controls={id + '-list'}
        aria-activedescendant={active ? id + '-' + active : undefined}
        onChange={e => browse('', e.target.value)}
        onKeyDown={e => {
          if (e.nativeEvent.isComposing) return
          if (e.key === 'Enter' && active) save(active)
          else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && keys.length) {
            const next = (cursor + (e.key === 'ArrowDown' ? 1 : -1) + keys.length) % keys.length
            highlight(next)
            document.getElementById(id + '-' + keys[next])?.scrollIntoView({ block: 'nearest' })
          } else return
          e.preventDefault()
        }} />
      {query && <button aria-label="清空搜索" onClick={() => browse()}><X /></button>}
    </div>
    <div className="algorithm-body">
      <nav aria-label="算法类别">
        <button aria-pressed={!family} onClick={() => browse()}>全部算法</button>
        {categories.map(([name, items]) =>
          <button key={name} aria-label={name} aria-pressed={family === name}
            onClick={() => browse(name)}>{name}<small>{items.length}</small></button>)}
      </nav>
      <div key={JSON.stringify([filter, family, query])} className="algorithm-list" id={id + '-list'} role="listbox" aria-label="可选算法">
        {[...groups].map(([group, items]) => !!items.length && <div key={group} role="group" aria-label={group}>
          <div className="algorithm-group">{group}{needle && ' · ' + items.length}</div>
          {items.map(key => <div key={key} id={id + '-' + key} role="option" aria-selected={key === value}
            className={key === active ? 'active' : ''} onClick={() => save(key)}>
            <div>{label(key)}{estimators[key] && <small>{key}</small>}</div>
            {key === value && <Check aria-label="已选" />}
            <small className={estimators[key]?.task}>{estimators[key] ? tasks[estimators[key].task] : '随任务切换'}</small>
          </div>)}
        </div>)}
        {!keys.length && <div role="status">没有匹配的算法。<button onClick={() => { setFilter(task); browse() }}>重置筛选</button></div>}
      </div>
    </div>
  </>
}

export function AlgorithmPicker(props: Props) {
  const { id, value, task, estimators, optionLabels, save } = props
  const menu = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const selected = estimators[value]
  function choose(key: string) {
    if (estimators[key]) recent = [key, ...recent.filter(item => item !== key)].slice(0, 3)
    menu.current?.hidePopover()
    if (value !== key) save(key)
  }

  return <>
    <button type="button" className="algorithm-trigger" id={id} popoverTarget={id + '-menu'}
      aria-expanded={open} aria-haspopup="dialog">{optionLabels?.[value] ?? value}<ChevronDown /></button>
    <div ref={menu} id={id + '-menu'} className="algorithm-menu" popover="auto" role="dialog" aria-label="选择算法"
      onToggle={e => setOpen(e.newState === 'open')} onKeyDown={e => e.stopPropagation()}>
      {open && <Choices {...props} save={choose} />}
    </div>
    {selected && <small>{tasks[selected.task]} · {value}</small>}
    {selected && task !== 'auto' && task !== selected.task &&
      <small role="alert">当前算法仅适用于{tasks[selected.task]}任务，请更换算法或预测任务。</small>}
  </>
}
