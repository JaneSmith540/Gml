import type { Workflow } from './workflow'
import './comparison.css'

type Score = {
  report: string
  model: string | null
  estimator: string | null
  source: string
  target: string
  predicted: string
  count: number | null
  folds: number
  metrics: Record<string, number | null>
}

export type Comparison = {
  task: string
  taskLabel: string
  comparable: boolean
  metrics: { key: string; label: string; minimize: boolean }[]
  rows: Score[]
}[]

type Props = { comparison: Comparison; graph: Workflow }

function comparisonHint(task: string) {
  if (task === 'quantile') return '请比较分位数组合相同的模型。'
  if (task === 'multilabel') return '请比较标签列相同的模型。'
  if (task === 'multioutput') return '请比较目标列相同的模型。'
  return '请比较同一任务的模型。'
}

export function ModelComparison({ comparison, graph }: Props) {
  function name(id: string) {
    const [key, output] = id.split('.')
    return (graph.nodes[key].name || key) + (output ? '.' + output : '')
  }

  return <div className="model-comparison">
    {comparison.map(({ task, taskLabel, comparable, metrics, rows }) => {
      return <section key={rows[0].report}>
        <div className="comparison-intro">
          <h2>{taskLabel} · {rows.length} 份评估</h2>
          {rows.length === 1 ? <p>{comparisonHint(task)}</p>
            : comparable ? <p>输入、目标列和评估样本一致。↑ 越高越好，↓ 越低越好。</p>
              : <p className="comparison-warning">请先核对数据来源、目标列和分折是否一致，再比较得分。</p>}
        </div>
        <table aria-label={taskLabel + '模型对比'}>
          <thead><tr>
            <th scope="col">模型或预测列<small>评估拼图</small></th>
            <th scope="col">输入 · 目标列<small>评估样本</small></th>
            {metrics.map(({ key, label, minimize }) => <th scope="col" key={key}
              title={minimize ? '越低越好' : '越高越好'}>{label} {minimize ? '↓' : '↑'}</th>)}
          </tr></thead>
          <tbody>{rows.map(row => {
            const model = row.model ? name(row.model) + ' · ' + row.estimator : row.predicted
            const source = name(row.source) + ' · ' + row.target
            return <tr key={row.report}>
              <th scope="row" title={model}>
                {model}
                <small title={row.report}>{name(row.report)}</small>
              </th>
              <td title={row.source}>
                {source}
                <small>{row.count === null ? '行数未知' : row.count + ' 行'}
                  {row.folds > 0 && ' · ' + row.folds + ' 折'}</small>
              </td>
              {metrics.map(({ key }) => {
                const score = row.metrics[key]
                return <td key={key} title={score === null ? '指标未定义' : String(score)}>
                  {score === null ? '—' : Number(score.toPrecision(6))}
                </td>
              })}
            </tr>
          })}</tbody>
        </table>
      </section>
    })}
  </div>
}
