import { ChevronDown } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { Param } from './workflow.ts'

export type Estimator = {
  task: 'classification' | 'regression'
  group: string
  aliases: string[]
  maxDepth: boolean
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

export function AlgorithmPicker({ id, value, task, estimators, options, optionLabels, save }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [query, search] = useState<string>()
  const [index, highlight] = useState<number>()
  const open = query !== undefined
  const needle = query?.trim().toLowerCase() ?? ''
  const label = (key: string) => optionLabels?.[key] ?? key
  const matches = (model: Estimator) => task === 'auto' || task === model.task
  const selected = estimators[value]
  const lastUsed = needle ? [] : recent.filter(key => estimators[key] && matches(estimators[key]))
  const groups = new Map<string, string[]>([['常用', []], ['最近使用', lastUsed]])
  for (const key of open ? options ?? [] : []) {
    const model = estimators[key]
    if (lastUsed.includes(key) || (model && !matches(model))) continue
    const terms = [key, label(key), model?.group ?? '', ...(model?.aliases ?? [])]
    if (needle && !terms.some(term => term.toLowerCase().includes(needle))) continue
    const group = model?.group ?? '常用'
    const items = groups.get(group) ?? []
    if (needle === key.toLowerCase() || needle === label(key).toLowerCase()) items.unshift(key)
    else items.push(key)
    groups.set(group, items)
  }
  const keys = [...groups.values()].flat()
  const cursor = index ?? Math.max(0, keys.indexOf(value))
  const active = keys[cursor]

  useEffect(() => {
    const list = document.getElementById(id + '-list')
    list?.scrollTo(0, 0)
    list?.scrollIntoView({ block: 'nearest' })
  }, [query, id])

  function choose(key: string) {
    if (estimators[key]) recent = [key, ...recent.filter(item => item !== key)].slice(0, 3)
    if (value !== key) save(key)
    input.current?.blur()
  }

  return <>
    <div className="algorithm-input">
      <input ref={input} id={id} role="combobox" autoComplete="off" spellCheck={false}
        placeholder="搜索中文名、类名、缩写或类别" value={query ?? label(value)}
        aria-expanded={open} aria-autocomplete="list" aria-controls={open ? id + '-list' : undefined}
        aria-activedescendant={open && active ? id + '-' + active : undefined}
        onFocus={() => search('')} onBlur={() => { search(undefined); highlight(undefined) }}
        onChange={e => { search(e.target.value); highlight(0) }}
        onKeyDown={e => {
          if (e.nativeEvent.isComposing) return
          if (e.key === 'Escape') input.current?.blur()
          else if (e.key === 'Enter' && active) choose(active)
          else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && keys.length) {
            const next = (cursor + (e.key === 'ArrowDown' ? 1 : -1) + keys.length) % keys.length
            highlight(next)
            document.getElementById(id + '-' + keys[next])?.scrollIntoView({ block: 'nearest' })
          } else return
          e.preventDefault()
        }} />
      <ChevronDown aria-hidden="true" />
    </div>
    {open && <div className="algorithm-list" id={id + '-list'} role="listbox" aria-label="可选算法"
      onMouseDown={e => e.preventDefault()}>
      {[...groups].map(([group, items]) => items.length > 0 && <div key={group} role="group" aria-label={group}>
        <small>{group}</small>
        {items.map(key => <div key={key} id={id + '-' + key} role="option" aria-selected={key === value}
          className={key === active ? 'active' : ''} onClick={() => choose(key)}>
          {label(key)}
          {estimators[key] && <small>{tasks[estimators[key].task]} · {key}</small>}
        </div>)}
      </div>)}
      {!keys.length && <small role="status">没有匹配的算法，请换个关键词或检查预测任务。</small>}
    </div>}
    {selected && !open && <small>{tasks[selected.task]} · {value}</small>}
    {selected && !matches(selected) && <small role="alert">当前算法仅适用于{tasks[selected.task]}任务，请更换算法或预测任务。</small>}
  </>
}
