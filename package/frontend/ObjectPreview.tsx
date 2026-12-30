import { useState } from 'react'
import { ChevronRight } from 'lucide-react'
import './object-preview.css'

type Metric = { label: string; value: unknown }
export type ModelInfo = {
  task: string
  parameters: { name: string; value: unknown }[]
  importance?: number[]
  evaluations: { name: string; metrics: Metric[] }[]
}

export function display(value: unknown) {
  if (value == null) return '—'
  if (typeof value === 'boolean') return value ? '开启' : '关闭'
  return typeof value === 'number' ? String(Number(value.toPrecision(6))) : String(value)
}

function Metrics({ items }: { items: Metric[] }) {
  return <dl>{items.map(({ label, value }) =>
    <div key={label}><dt>{label}</dt><dd>{display(value)}</dd></div>)}</dl>
}

export function ModelPreview({ model, columns, stats }: { model: ModelInfo; columns: string[]; stats: Metric[] }) {
  const [page, choose] = useState('模型概览')
  const [query, search] = useState('')
  const tabs = ['模型概览', '训练参数', '特征']
  if (model.evaluations.length) tabs.push('评估结果')
  const filter = (key: string) => key.toLowerCase().includes(query.toLowerCase().trim())
  const features = columns.map((name, i) => ({ name, weight: model.importance?.[i] }))
    .filter(item => filter(item.name)).sort((a, b) => (b.weight ?? 0) - (a.weight ?? 0))
  const params = model.parameters.filter(item => filter(item.name))
  const max = features[0]?.weight || 1
  return <>
    <div className="result-pages preview-tabs">
      {tabs.map(label => <button key={label} aria-pressed={page === label}
        onClick={() => { choose(label); search('') }}>{label}</button>)}
      {(page === '训练参数' || page === '特征') && <input type="search" value={query}
        placeholder={page === '训练参数' ? '搜索参数' : '搜索特征'} onChange={e => search(e.target.value)} />}
    </div>
    <div className="result-scroll model-view" key={page}>
      {page === '模型概览' && <>
        <Metrics items={[{ label: '任务类型', value: model.task }, ...stats]} />
        <section className="result-names">
          <h2>特征列 · {columns.length}</h2>
          {columns.slice(0, 16).map(name => <code key={name}>{name}</code>)}
          {columns.length > 16 && <button onClick={() => choose('特征')}>查看全部特征 <ChevronRight /></button>}
        </section>
      </>}
      {page === '训练参数' && (params.length ? <table aria-label="训练参数">
        <thead><tr><th>参数名</th><th>训练时的值</th></tr></thead>
        <tbody>{params.map(item => <tr key={item.name}><td>{item.name}</td>
          <td title={display(item.value)}>{item.value === null ? 'None' : display(item.value)}</td></tr>)}</tbody>
      </table> : <p>{query ? '没有匹配的参数' : '这个模型没有可展示的参数。'}</p>)}
      {page === '特征' && (features.length ? <table aria-label="特征列表">
        <thead><tr><th>特征名</th>{model.importance && <th>特征重要性</th>}</tr></thead>
        <tbody>{features.map(({ name, weight }) => <tr key={name}><td title={name}>{name}</td>
          {weight !== undefined && <td><div className="feature-weight"><span><i style={{ width: weight / max * 100 + '%' }} /></span>
            {(weight * 100).toFixed(2)}%</div></td>}</tr>)}</tbody>
      </table> : <p>没有匹配的特征</p>)}
      {page === '评估结果' && model.evaluations.map(({ name, metrics }, i) =>
        <section key={i}><h2>{name} · 整体指标</h2><Metrics items={metrics} /></section>)}
    </div>
  </>
}
