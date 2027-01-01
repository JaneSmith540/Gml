import { useRef, useState } from 'react'
import { ChevronDown, Minus, Plus, RotateCcw } from 'lucide-react'
import { choiceLabels, modelLabels } from './modelLabels'
import { parseNumbers, relevant, type Fields, type ModelField } from './modelFields'
import './model-parameters.css'

type Options = Record<string, unknown>
type SettingProps = {
  name: string
  field: ModelField
  value: unknown
  changed: boolean
  save: (value: unknown) => void
}

// 首屏突出影响模型行为的参数，其余按 sklearn 参数名排列。
const primary = [
  'base_model', 'second_model', 'threshold', 'thresholds', 'k_best', 'radius', 'n_components',
  'kernel', 'nu', 'C', 'epsilon', 'gamma', 'degree', 'coef0', 'probability',
  'n_estimators', 'n_neighbors', 'weights', 'metric', 'hidden_layer_sizes', 'activation',
  'strategy', 'criterion', 'alpha', 'alphas', 'learning_rate', 'loss', 'solver', 'penalty',
  'min_samples_split', 'min_samples_leaf', 'max_features', 'fit_intercept', 'max_iter',
]

function choice(value: string | boolean | null) {
  if (value === null) return '不指定'
  if (typeof value === 'boolean') return value ? '开启' : '关闭'
  const label = choiceLabels[value]
  if (!label) return value
  return value.length > 7 ? label : label + '（' + value + '）'
}

function Setting({ name, field, value, changed, save }: SettingProps) {
  const label = field.label ?? modelLabels[name] ?? name
  const [draft, edit] = useState<string>()
  const input = useRef<HTMLInputElement>(null)
  const { number, choices = [], list, defaultFraction } = field
  const preset = choices.some(item => item === value)
  // 切回普通回归时保留已填的多个分位数，用户可以直接改成一个数。
  const sequence = list || field.quantiles
  const numeric = number && (typeof value === 'number' || (sequence && Array.isArray(value)))
  const toggle = !number && choices.length === 2 && choices.every(v => typeof v === 'boolean')
  const all = defaultFraction && !changed && draft === undefined
  const custom = !all && (draft !== undefined || numeric)
  const text = Array.isArray(value) ? value.join(', ') : String(value)
  const many = field.list || field.quantiles === 'many'
  const current = draft ?? text
  // 点击加号后等待输入下一个值。直接离开时忽略空白的末项。
  const waiting = many && /[,，]\s*$/.test(current)
  const parsed = draft === undefined ? undefined : parseNumbers(waiting ? draft.replace(/[,，]\s*$/, '') : draft, field)
  function resizeList(add: boolean) {
    const parts = current.split(/[,，]/)
    if (add) parts.push('')
    else parts.pop()
    const next = parts.map(part => part.trim()).join(', ')
    edit(next)
    if (!add) {
      const result = parseNumbers(next, field)
      if (!result.error) {
        edit(undefined)
        save(result.value)
      }
    } else {
      input.current?.focus()
      requestAnimationFrame(() => input.current?.setSelectionRange(next.length, next.length))
    }
  }
  const select = choices.length > 0 || defaultFraction

  return <div className="model-setting">
    <div className="model-name" title={name}>
      <span>{label}</span>
      {changed && <button type="button" aria-label={'重置' + label} title="恢复默认值" onClick={() => save(undefined)}>
        <RotateCcw aria-hidden="true" />
      </button>}
    </div>
    {!numeric && !preset ? <small>已在 JSON 中设置</small> :
      toggle ? <input type="checkbox" aria-label={label} checked={value === true} onChange={e => save(e.target.checked)} /> :
      <div className="model-input">
        {select && <select aria-label={label}
          value={all ? 'all' : custom ? 'custom' : String(value)}
          onChange={e => {
            const key = e.target.value
            if (key === 'custom') edit('')
            else {
              edit(undefined)
              save(choices.find(item => String(item) === key))
            }
          }}>
          {defaultFraction && <option value="all">全部（默认）</option>}
          {choices.map(item => <option key={String(item)} title={String(item)} value={String(item)}>{choice(item)}</option>)}
          {number && <option value="custom">自定义</option>}
        </select>}
        {custom && <input ref={input}
          aria-label={(select ? '自定义' : '') + label} type={sequence ? 'text' : 'number'}
          autoFocus={select && draft === ''} step={number === 'int' ? 1 : 'any'}
          min={number === 'both' ? undefined : field.min} max={field.max}
          title={number === 'both' ? '整数表示数量，0 到 1 之间的小数表示比例。' : undefined}
          value={current} aria-invalid={!!parsed?.error}
          onChange={e => edit(e.target.value)}
          onKeyDown={e => {
            if (e.key === 'Enter' && !e.nativeEvent.isComposing) e.currentTarget.blur()
            if (e.key === 'Escape') { e.stopPropagation(); edit(undefined) }
          }}
          onBlur={() => {
            if (!parsed || parsed.error) return
            edit(undefined)
            if (JSON.stringify(parsed.value) !== JSON.stringify(value)) save(parsed.value)
          }} />}
        {custom && many && <div className="number-list-actions" onMouseDown={event => event.preventDefault()}>
          <button type="button" aria-label={'移除最后一个' + label} title="移除最后一项"
            disabled={!/[,，]/.test(current)} onClick={() => resizeList(false)}><Minus /></button>
          <button type="button" aria-label={'添加' + label} title="在末尾添加一项"
            disabled={waiting || !!parsed?.error} onClick={() => resizeList(true)}><Plus /></button>
        </div>}
      </div>}
    {parsed?.error ? <small role="alert">{parsed.error} 此项尚未应用。</small> :
      field.quantiles === 'many' ? <small>填写大于 0、小于 1 的数。多个分位数用逗号分隔，如 0.1, 0.5, 0.9。</small> :
      list && <small>多个数值用逗号分隔。</small>}
  </div>
}

type Props = { compact?: boolean; fields: Fields; options: Options; save: (options: Options) => void }

export function ModelParameters({ fields, options, save, compact }: Props) {
  const [expanded, setExpanded] = useState(false)
  const visible = (key: string, values: Options) => relevant(key,
    values.kernel ?? fields.kernel?.default, values.criterion ?? fields.criterion?.default)
  const keys = Object.keys(fields).filter(key => visible(key, options))
  const priority = fields.quantile?.quantiles ? ['quantile', ...primary] : primary
  const common = priority.filter(key => keys.includes(key)).slice(0, fields.kernel ? 7 : 5)
  if (!common.length) common.push(...keys.slice(0, 3))
  const more = keys.filter(key => !common.includes(key))
  const edited = Object.keys(options).length

  function change(key: string, value: unknown) {
    const next = { ...options, [key]: value }
    // 只保存改动。部分模型的默认比例 1.0 与用户指定的整数 1 含义不同。
    if (value === undefined || (!fields[key].defaultFraction && JSON.stringify(value) === JSON.stringify(fields[key].default))) {
      delete next[key]
    }
    if (key === 'kernel' || key === 'criterion') {
      for (const name of Object.keys(next)) if (!visible(name, next)) delete next[name]
    }
    save(next)
  }

  function render(key: string) {
    const field = fields[key]
    const changed = Object.hasOwn(options, key)
    const value = changed ? options[key] : field.default
    return <Setting key={key + ':' + JSON.stringify(options[key])} name={key} field={field}
      changed={changed} value={value} save={value => change(key, value)} />
  }

  // 独立算法只展示已登记的常用参数，单项重置不会清除 JSON 中的其他设置。
  if (compact) return <div className="model-parameters">{Object.keys(fields).map(render)}</div>
  return <div className="model-parameters">
    {!!edited && <div className="model-heading">
      <button type="button" onClick={() => save({})}>恢复默认值</button>
    </div>}
    {common.map(render)}
    {!!more.length && <div hidden={!expanded}>{more.map(render)}</div>}
    {!!edited && <small>切换算法会重置模型参数，可用「撤销」恢复。</small>}
    {!!more.length && <button type="button" className="model-toggle" aria-expanded={expanded}
      onClick={() => setExpanded(!expanded)}>
      {expanded ? '收回' : `更多参数（${more.length}）`}<ChevronDown aria-hidden="true" />
    </button>}
  </div>
}
