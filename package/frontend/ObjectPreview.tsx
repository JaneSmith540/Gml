import { useState } from 'react'
import { ChevronRight } from 'lucide-react'
import { FeaturePreview, type ImportanceControls } from './FeaturePreview'
import { TrainingCurve, type CurveData } from './TrainingCurve'
import './object-preview.css'

export type { ImportanceControls, PermutationResult } from './FeaturePreview'

type Metric = { label: string; value: unknown }
export type ModelInfo = {
  task: string
  parameters: { name: string; value: unknown }[]
  trainingCurve?: CurveData
  importance?: number[]
  importanceIsShare?: boolean
  importanceMethods?: string[]
  coefficients?: { values: number[][]; classes: string[] }
  hasValidation?: boolean
  permutationColumns?: string[]
  permutationMetrics?: string[]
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

const methods: Record<string, string> = {
  coefficient: '模型系数', impurity: '不纯度下降', permutation: '置换重要性', features: '仅查看特征',
}

type ModelProps = { model: ModelInfo; columns: string[]; stats: Metric[]; importance?: ImportanceControls }

export function ModelPreview({ model, columns, stats, importance }: ModelProps) {
  const [page, choose] = useState('模型概览')
  const [query, search] = useState('')
  const available = model.importanceMethods ?? (model.importance ? ['impurity'] : [])
  // 只有置换可用时，仍允许搜索独热编码后的特征名。
  const options = available[0] === 'permutation' ? ['features', ...available] : available
  const [method, selectMethod] = useState(options[0])
  const [category, selectCategory] = useState(-1)
  const classes = model.coefficients?.classes ?? []
  const tabs = ['模型概览', '训练参数', '训练过程', '特征']
  if (model.evaluations.length) tabs.push('评估结果')
  const filter = (key: string) => key.toLowerCase().includes(query.toLowerCase().trim())
  const params = model.parameters.filter(item => filter(item.name))
  return <>
    <div className="result-pages preview-tabs">
      {tabs.map(label => <button key={label} aria-pressed={page === label}
        onClick={() => { choose(label); search('') }}>{label}</button>)}
      {page === '特征' && options.length > 0 && <>
        <span className="feature-method">计算方法
          {options.length === 1 ? <strong>{methods[method]}</strong> :
            <select aria-label="计算方法" value={method} onChange={event => selectMethod(event.target.value)}>
              {options.map(id => <option key={id} value={id}>{methods[id]}</option>)}
            </select>}
        </span>
        {method === 'coefficient' && classes.length > 1 && <label>类别
          <select aria-label="类别" value={category} onChange={event => selectCategory(Number(event.target.value))}>
            <option value={-1}>全部类别</option>
            {classes.map((name, index) => <option key={index} value={index}>{name}</option>)}
          </select>
        </label>}
      </>}
      {(page === '训练参数' || page === '特征') && <input type="search" value={query}
        aria-label={page === '训练参数' ? '搜索参数' : '搜索特征'} placeholder={page === '训练参数' ? '搜索参数' : '搜索特征'} onChange={e => search(e.target.value)} />}
    </div>
    <FeaturePreview active={page === '特征'} model={model} columns={columns} method={method}
      category={category} filter={filter} controls={importance} />
    {page !== '特征' && <div className="result-scroll model-view" key={page}>
      {page === '模型概览' && <>
        <Metrics items={[{ label: '任务类型', value: model.task }, ...stats]} />
        <section className="result-names">
          <h2>特征列 · {columns.length}</h2>
          {columns.slice(0, 16).map(name => <code key={name}>{name}</code>)}
          {columns.length > 16 && <button onClick={() => choose('特征')}>查看全部特征 <ChevronRight /></button>}
        </section>
      </>}
      {page === '训练过程' && (model.trainingCurve ? <TrainingCurve data={model.trainingCurve} /> :
        <p>这个模型没有记录逐轮损失。要查看 Epoch 曲线，可选用多层感知机，求解器选择 Adam 或 SGD。</p>)}
      {page === '训练参数' && (params.length ? <table aria-label="训练参数">
        <thead><tr><th>参数名</th><th>训练时的值</th></tr></thead>
        <tbody>{params.map(item => <tr key={item.name}><td>{item.name}</td>
          <td title={display(item.value)}>{item.value === null ? 'None' : display(item.value)}</td></tr>)}</tbody>
      </table> : <p>{query ? '没有匹配的参数' : '这个模型没有可展示的参数。'}</p>)}
      {page === '评估结果' && model.evaluations.map(({ name, metrics }, i) =>
        <section key={i}><h2>{name} · 整体指标</h2><Metrics items={metrics} /></section>)}
    </div>}
  </>
}
