import { Check, ChevronDown, Search, X } from 'lucide-react'
import { useRef, useState } from 'react'
import type { Param } from './workflow.ts'
import { inputKey, searchAlgorithms, type SearchCatalog } from './algorithmSearch'
import { algorithmOptions, taskConflict, type Estimator, type ModelCatalog } from './modelFields'
import './algorithm-picker.css'

type Props = Param & ModelCatalog & {
  id: string
  value: string
  task: string
  define: boolean
  estimators: Record<string, Estimator>
  searchCatalog: SearchCatalog
  save: (value: string) => void
}

// 同一页面的训练拼图共享最近使用记录，不写进工作流。
let recent: string[] = []

function Choices(props: Props) {
  const { id, value, task, searchCatalog, optionLabels = {}, save } = props
  const input = useRef<HTMLInputElement>(null)
  const [filter, setFilter] = useState('')
  const [family, setFamily] = useState('')
  const [query, setQuery] = useState('')
  const [index, highlight] = useState<number>()
  const { modalities, tasks, providers, execution } = searchCatalog
  // 固定的预测任务限制可用算法，面板里的筛选只在打开期间生效。
  const { estimators, options } = algorithmOptions(props, task, props.define)
  const models = Object.values(estimators)
  const supported = new Set(Object.values(props.estimators).map(inputKey))
  const inputs = new Set(models.map(inputKey))
  const inputLabels = { ...modalities }
  for (const key of supported) inputLabels[key] = key.split('+').map(id => modalities[id]).join(' + ')
  const defaultInput = inputs.size === 1 ? [...inputs][0] : ''
  const [modality, setModality] = useState(defaultInput)
  const [provider, setProvider] = useState('')
  const matchesInput = (model: Estimator) => !modality || inputKey(model) === modality
  const matching = models.filter(matchesInput)
  const libraries = Object.entries(providers).filter(([key]) => matching.some(model => model.provider === key))
  const types = Object.keys(execution).filter(key => execution[key] &&
    matching.some(model => (!provider || model.provider === provider) && model.tasks.includes(key)))
  const available = options.filter(key => {
    const model = estimators[key]
    if (!model) return !filter && !provider && (!modality || modality === 'tabular')
    return matchesInput(model) &&
      (!provider || provider === model.provider) &&
      (!filter || model.tasks.includes(filter))
  })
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
  if (query.trim()) {
    groups.set('搜索结果', searchAlgorithms(available, query, optionLabels, estimators, searchCatalog))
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

  function reset() {
    setModality(defaultInput)
    setProvider('')
    setFilter('')
    browse()
  }

  const keyword = query.trim().toLowerCase()
  const piece = Object.entries(searchCatalog.taskPieces ?? {})
    .find(([key, label]) => [key, tasks[key], label].includes(keyword))?.[1]
  const unavailable = [
    ...Object.keys(execution).filter(key => !execution[key]),
    ...Object.keys(modalities).filter(key => !supported.has(key)),
  ]
  const unsupported = unavailable.find(key => key === keyword || (tasks[key] ?? modalities[key]) === keyword)
  function inputHint() {
    if (!keyword || props.define) return
    const names = searchAlgorithms(Object.keys(props.estimators), query, optionLabels, props.estimators, searchCatalog)
    const models = names.map(name => props.estimators[name])
    const input = [...supported].find(key => key === keyword || inputLabels[key] === keyword) ??
      (models.length && inputKey(models[0]))
    if (!input) return
    const candidates = models.filter(model => inputKey(model) === input)
    if (input === modality) {
      const first = candidates[0]
      if (!first || filter || provider || first.tasks.length !== 1) return
      const [type] = first.tasks
      const family = type === 'multilabel' || type === 'binary' ? tasks.classification :
        type === 'multioutput' ? tasks.regression : undefined
      if (family) return `请选择「${family}」，再将「${family}类型」设为「${tasks[type]}」。`
      return
    }
    const changeInput = `将「输入模态」设为「${inputLabels[input]}」`
    if (candidates.some(model => model.task === task || model.tasks.includes(task))) return `请${changeInput}。`
    const choices = [...new Set(candidates.map(model => tasks[model.task]))]
    if (!choices.length) return
    const changeTask = `请选择「${choices.join('」或「')}」`
    return input === 'time_series' ? `${changeTask}。` : `${changeTask}，再${changeInput}。`
  }
  const example = modality === 'time_series' ? '季节' :
    modality && modality !== 'tabular' ? inputLabels[modality] : `sklearn ${tasks[task] ?? '多分类'}`
  return <>
    <div className="algorithm-header">
      <strong>选择算法</strong>
      <small>{keys.filter(key => estimators[key]).length} 个模型</small>
      <button aria-label="关闭算法选择" popoverTarget={id + '-menu'} popoverTargetAction="hide"><X /></button>
    </div>
    <div className="algorithm-search">
      <Search aria-hidden="true" />
      <input autoFocus ref={input} role="combobox" aria-label="搜索算法" autoComplete="off" spellCheck={false}
        placeholder={`搜索算法、类别或模型库，例如 ${example}`} value={query}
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
    <div className="algorithm-filters">
      <select aria-label="数据模态" value={modality}
        onChange={event => { setModality(event.target.value); setProvider(''); setFilter(''); browse('', query) }}>
        {inputs.size > 1 && <option value="">全部模态</option>}
        {Object.entries(inputLabels).map(([key, label]) =>
          <option key={key} value={key} disabled={!inputs.has(key)}>
            {label}{!inputs.has(key) && (supported.has(key) ? '（在训练面板切换）' : '（暂未支持）')}
          </option>)}
      </select>
      {types.length > 1 && <div className="algorithm-tasks" role="group" aria-label="按任务筛选">
        {['', ...types].map(key =>
          <button key={key} aria-pressed={filter === key} onClick={() => { setFilter(key); browse('', query) }}>
            {key ? tasks[key] : '全部'}
          </button>)}
      </div>}
      {libraries.length === 1 ? <small>{libraries[0][1]}</small> :
        <select aria-label="模型库" value={provider}
          onChange={event => { setProvider(event.target.value); setFilter(''); browse('', query) }}>
          <option value="">全部模型库</option>
          {libraries.map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>}
    </div>
    <div className="algorithm-body">
      <nav aria-label="算法类别">
        <button aria-pressed={!family} onClick={() => browse()}>全部算法</button>
        {categories.map(([name, items]) =>
          <button key={name} aria-label={name} aria-pressed={family === name}
            onClick={() => browse(name)}>{name}<small>{items.length}</small></button>)}
      </nav>
      <div key={JSON.stringify([modality, provider, filter, family, query])} className="algorithm-list" id={id + '-list'} role="listbox" aria-label="可选算法">
        {[...groups].map(([group, items]) => !!items.length && <div key={group} role="group" aria-label={group}>
          <div className="algorithm-group">{group}{query.trim() && ' · ' + items.length}</div>
          {items.map(key => <div key={key} id={id + '-' + key} role="option" aria-selected={key === value}
            className={key === active ? 'active' : ''} onClick={() => save(key)}>
            <div>
              {optionLabels[key] ?? key}
              {estimators[key] && <small>{key}</small>}
              {estimators[key]?.requirement && <small className="model-requirement">{estimators[key].requirement}</small>}
            </div>
            {key === value && <Check aria-label="已选" />}
            <small className={estimators[key]?.task}>{estimators[key] ? estimators[key].tasks.map(t => tasks[t]).join(' · ') : '随任务切换'}</small>
          </div>)}
        </div>)}
        {!keys.length && <div role="status">
          {piece ? `请从「添加拼图」中选择「${piece}」。` :
            unsupported ? `暂未支持「${tasks[unsupported] ?? modalities[unsupported]}」。` : inputHint() ?? '没有匹配的算法。'}
          <button onClick={reset}>重置筛选</button>
        </div>}
      </div>
    </div>
  </>
}

export function AlgorithmPicker(props: Props) {
  const { id, value, task, estimators, optionLabels, save } = props
  const { tasks } = props.searchCatalog
  const menu = useRef<HTMLDivElement>(null)
  const [open, setOpen] = useState(false)
  const selected = estimators[value]
  const conflict = !props.define && taskConflict(props, value, task)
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
    {selected && <small>{selected.tasks.map(key => tasks[key]).join(' · ')} · {value}</small>}
    {!conflict && selected?.requirement && <small className="model-requirement">{selected.requirement}</small>}
    {conflict && <small role="alert">当前算法仅适用于{conflict}任务，请更换算法或预测任务，或调整输入模态。</small>}
  </>
}
