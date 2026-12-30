import { useState } from 'react'
import { operationFields } from './operationFields'
import type { Param } from './workflow.ts'

type Operation = {
  task: string
  label: string
  inputs: string
  outputs: string
  target: boolean
  defaults: Record<string, unknown>
}

export type OperationFields = {
  tasks: Record<string, string>
  operations: Record<string, Operation>
}

type Props = Param & OperationFields & { id: string; value: string; save: (method: string) => void }

// 工作流只保存算法。无论是按任务选取还是直接搜索，都从同一个算法反查任务。
export function OperationPicker({ id, value, save, label, tasks, operations }: Props) {
  const [query, setQuery] = useState('')
  const selected = Object.hasOwn(operations, value) ? operations[value] : undefined
  const common = selected ? operationFields(value, selected.defaults) : {}
  const extra = Object.fromEntries(Object.entries(selected?.defaults ?? {}).filter(([key]) =>
    key !== 'sparse_output' && !Object.hasOwn(common, key)))
  const choices = Object.entries(operations)
  const groups = Object.entries(tasks).filter(([key]) => choices.some(([, item]) => item.task === key))
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean)
  const results = terms.length ? choices.filter(([, item]) =>
    terms.every(word => (tasks[item.task] + ' ' + item.label).toLowerCase().includes(word))) : []
  function choose(name: string) {
    setQuery('')
    if (value !== name) save(name)
  }
  return <>
    <div className="field">
      <label htmlFor={id + '-task'}>任务</label>
      <select id={id + '-task'} value={selected?.task ?? ''} onChange={event => {
        const first = choices.find(([, item]) => item.task === event.target.value)
        if (first) choose(first[0])
      }}>
        {!selected && <option value="" disabled>请选择任务</option>}
        {groups.map(([key, title]) => <option key={key} value={key}>{title}</option>)}
      </select>
    </div>
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={event => choose(event.target.value)}>
        {!selected && <option value={value} disabled>{value}</option>}
        {choices.filter(([, item]) => item.task === selected?.task).map(([key, item]) =>
          <option key={key} value={key}>{item.label}</option>)}
      </select>
      {!selected && <small role="alert">找不到此算法，请重新选择任务。</small>}
    </div>
    <div className="field operation-search">
      <label htmlFor={id + '-search'}>搜索算法</label>
      <input type="search" placeholder="跨任务搜索名称或类名" id={id + '-search'}
        value={query} onChange={event => setQuery(event.target.value)}
        onKeyDown={event => {
          if (event.nativeEvent.isComposing) return
          if (event.key === 'Enter' && results.length) {
            event.preventDefault()
            choose(results.find(([name]) => name.toLowerCase() === query.trim().toLowerCase())?.[0] ?? results[0][0])
          }
          if (event.key === 'Escape') setQuery('')
        }} />
      {!!terms.length && (results.length ?
        <div role="group" aria-label="算法搜索结果">
          {results.map(([key, item]) => <button key={key} onClick={() => choose(key)}>
            {item.label}<small>{tasks[item.task]}</small>
          </button>)}
        </div> : <small role="status">没有匹配的算法。</small>)}
    </div>
    {selected && <div className="operation-info">
      <strong>{selected.label}</strong>
      <small>{selected.target && '需要目标列。'}{selected.inputs}</small>
      <small>{selected.outputs}</small>
      {Object.keys(extra).length > 0 &&
        <small>展开「高级参数」可修改其他默认值 <code>{JSON.stringify(extra)}</code></small>}
    </div>}
  </>
}
