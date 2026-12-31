import { useState } from 'react'
import { Settings2 } from 'lucide-react'
import type { ModelInfo } from './ObjectPreview'

export type PermutationResult = {
  columns: string[]
  values: number[]
  std: number[]
  baseline: number
  metric: string
  repeats: number
  seed: number
  rows: number
}

export type ImportanceControls = {
  sources: { id: string; label: string }[]
  busy: boolean
  calculate: (options: { dataId: string; metric: string; repeats: number; seed: number }) => Promise<PermutationResult>
}

type Props = {
  active: boolean
  model: ModelInfo
  columns: string[]
  method?: string
  category: number
  filter: (name: string) => boolean
  controls?: ImportanceControls
}

type Series = {
  columns: string[]
  values?: number[]
  unit?: string
  std?: number[]
  signedCoefficients?: boolean
  format?: (value: number) => string
}

const decimal = (n: number) => n && Math.abs(n) < 0.001 ? n.toExponential(2) : n.toFixed(3)
const points = (n: number) => (n * 100).toFixed(2)
const percent = (n: number) => points(n) + '%'

function FeatureTable({ columns, values, unit, std, signedCoefficients, format = decimal, filter, raw = false }:
  Series & Pick<Props, 'filter'> & { raw?: boolean }) {
  // 过滤只改变可见的行。条形图始终使用整张表的刻度，保留负值与零线。
  const max = values?.reduce((largest, n) => Math.max(largest, Math.abs(n)), 0) || 1
  const centered = signedCoefficients || values?.some(n => n < 0)
  const rows = columns.map((name, index) => ({ name, index })).filter(row => filter(row.name))
  if (values) {
    const rank = (index: number) => signedCoefficients ? Math.abs(values[index]) : values[index]
    rows.sort((a, b) => rank(b.index) - rank(a.index))
  }
  if (!rows.length) return <p>{raw ? '没有匹配的原始列' : '没有匹配的特征'}</p>
  return <table aria-label="特征列表" className="feature-list">
    <thead><tr><th>{raw ? '原始列名' : '特征名'}</th>{unit && <th>特征重要性 · {unit}</th>}</tr></thead>
    <tbody>{rows.map(({ name, index }) => {
      const value = values?.[index]
      const width = Math.abs(value ?? 0) / max * (centered ? 50 : 100)
      return <tr key={name}><td title={name}>{name}</td>
        {unit && <td>{value === undefined ? '待计算' : <div className="feature-weight">
          <span aria-hidden="true" className={centered ? 'centered' : ''}>
            <i className={value < 0 ? 'negative' : ''} style={{ width: width + '%' }} />
          </span>
          <span className={std ? 'with-deviation' : ''}>{format(value)}{std && ' ± ' + format(std[index])}</span>
        </div>}</td>}
      </tr>
    })}</tbody>
  </table>
}

const metrics: Record<string, { label: string; change: string }> = {
  accuracy: { label: '准确率', change: '准确率下降（百分点）' },
  f1_macro: { label: '宏平均 F1', change: '宏平均 F1 下降' },
  rmse: { label: 'RMSE', change: 'RMSE 增加' },
  mae: { label: 'MAE', change: 'MAE 增加' },
  r2: { label: 'R²', change: 'R² 下降' },
}

function Permutation({ model, controls, filter, active }: Pick<Props, 'model' | 'controls' | 'filter' | 'active'>) {
  const options = model.permutationMetrics ?? []
  const [metric, selectMetric] = useState(options[0])
  const [dataId, selectData] = useState('')
  const [expanded, expand] = useState(false)
  const [repeats, repeat] = useState('5')
  const [seed, setSeed] = useState('42')
  const [pending, wait] = useState(false)
  const [last, save] = useState<{ key: string; result?: PermutationResult; error?: string }>()
  if (!active) return null

  const columns = model.permutationColumns ?? []
  const available = dataId ? controls?.sources.some(source => source.id === dataId) : model.hasValidation
  const busy = pending || controls?.busy
  const count = Number(repeats)
  const random = Number(seed)
  const problem = !available ? '请选择含目标列的验证数据。' :
    !Number.isInteger(count) || count < 1 || count > 30 ? '请将重复次数设为 1 到 30 的整数。' :
    !seed || !Number.isInteger(random) || random < 0 || random > 4294967295 ? '请将随机种子设为 0 到 4294967295 的整数。' :
    count * columns.length > 2000 ? '原始列数与重复次数的乘积不能超过 2000。请减少重复次数或特征列。' : ''

  // 数据版本、指标或计算设置变化后，不把上次的结果显示在新设置下。
  const key = JSON.stringify([dataId, metric, count, random])
  const current = !problem && key === last?.key ? last : undefined
  const result = current?.result
  const accuracy = metric === 'accuracy'
  async function run() {
    if (busy || problem || !controls || result) return
    wait(true)
    try {
      const calculated = await controls.calculate({ dataId, metric, repeats: count, seed: random })
      save({ key, result: calculated })
    } catch (error) {
      save({ key, error: (error as Error).message })
    } finally {
      wait(false)
    }
  }

  return <div className="result-scroll model-view">
    <div className="result-pages permutation-options">
      <label>验证数据<select aria-label="验证数据" value={dataId} disabled={busy} onChange={e => selectData(e.target.value)}>
        <option value="">{model.hasValidation ? '本次验证表' : '请选择验证数据'}</option>
        {controls?.sources.map(item => <option value={item.id} key={item.id}>{item.label}</option>)}
      </select></label>
      <label>评价指标<select aria-label="评价指标" value={metric} disabled={busy} onChange={e => selectMetric(e.target.value)}>
        {options.map(id => <option key={id} value={id}>{metrics[id].label}</option>)}
      </select></label>
      <button aria-expanded={expanded} onClick={() => expand(!expanded)}><Settings2 />高级设置</button>
      {expanded && <>
        <label>重复次数<input type="number" min="1" max="30" value={repeats} disabled={busy}
          onChange={e => repeat(e.target.value)} /></label>
        <label>随机种子<input type="number" min="0" max="4294967295" value={seed} disabled={busy}
          onChange={e => setSeed(e.target.value)} /></label>
      </>}
      <button className="calculate" onClick={run} disabled={!!problem || busy || !controls || !!result}>
        {pending ? '计算中…' : result ? '已计算' : '计算'}
      </button>
    </div>
    {current?.error && !pending ? <small role="alert">{current.error}</small> :
      <small role="status">{problem || (result ?
        `基准${metrics[metric].label} ${accuracy ? percent(result.baseline) : decimal(result.baseline)} · ${result.rows} 行 · ${result.repeats} 次置换 · 平均值 ± 标准差` :
        `按原始列置换 ${count} 次 · 随机种子 ${random}${columns.length ? ' · 预计预测 ' + (1 + columns.length * count) + ' 次' : ''} · 无需重新训练`)}</small>}
    {(result || columns.length > 0) && <FeatureTable raw columns={result?.columns ?? columns} filter={filter}
      unit={metrics[metric].change} values={result?.values} std={result?.std} format={accuracy ? points : decimal} />}
  </div>
}

function NativeFeatures({ columns, model, method, category, filter }: Props) {
  if (method === 'coefficient' && model.coefficients) {
    const { values, classes } = model.coefficients
    const average = values.length > 1 && category === -1
    const weights = average ? columns.map((_, index) =>
      values.reduce((sum, row) => sum + Math.abs(row[index]), 0) / values.length) : values[Math.max(0, category)]
    return <>
      <small>模型输入特征 · {average ? '各类别系数取绝对值后平均' :
        (classes.length === 1 ? '正类「' + classes[0] + '」 · ' : '') + '按系数绝对值降序'} · 未标准化时，系数大小受特征量纲影响。</small>
      <FeatureTable columns={columns} filter={filter} values={weights} signedCoefficients={!average}
        unit={average ? '平均绝对系数' : classes.length ? '类别系数' : '回归系数'} />
    </>
  }
  if (method === 'impurity' && model.importance) {
    const share = model.importanceIsShare !== false
    return <FeatureTable columns={columns} filter={filter} values={model.importance}
      unit={share ? '不纯度下降占比' : '树模型重要性'} format={share ? percent : decimal} />
  }
  return <>
    <small>{method === 'features' ? '模型输入特征 · 选择「置换重要性」可按原始列计算。' : '这个模型暂不支持计算特征重要性。'}</small>
    <FeatureTable columns={columns} filter={filter} />
  </>
}

export function FeaturePreview(props: Props) {
  const permutation = props.method === 'permutation'
  return <>
    <Permutation model={props.model} controls={props.controls} filter={props.filter} active={props.active && permutation} />
    {props.active && !permutation && <div className="result-scroll model-view" key={props.method}>
      <NativeFeatures {...props} />
    </div>}
  </>
}
