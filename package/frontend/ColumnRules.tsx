import { useState } from 'react'
import { Plus, Minus } from 'lucide-react'
import { targetNames, type ColumnResult } from './targets'
import type { Param } from './workflow'
import './column-rules.css'

export const scalingOptions: Record<string, string> = {
  zscore: 'Z-score', minmax: 'Min-Max（0 至 1）', none: '无', custom: '自定义',
}
export const defaultFormula = '(x - mean) / std'
type Rule = { fill?: string; scaling?: string; formula?: string }
type Props = {
  label: string; source?: ColumnResult; pending?: boolean
  params: Record<string, unknown>; fields: Record<string, Param>; scaling: string
  save: (rules?: Record<string, Rule>) => void
}

function choices(field: Param, exclude: string[] = []) {
  return field.options?.filter(key => !exclude.includes(key))
    .map(key => <option key={key} value={key}>{field.optionLabels?.[key]}</option>)
}

export function ColumnRules({ label, source, pending, params, fields, scaling, save }: Props) {
  const [draft, setDraft] = useState('')
  const rules = (params.column_rules ?? {}) as Record<string, Rule>
  const names = source?.columns ?? []
  const automatic = source?.defaultTarget ?? (names.includes('target') ? 'target' : '')
  const excluded = new Set([
    ...targetNames(source?.target ?? (params.target || automatic)),
    ...String(params.exclude ?? '').split(/[,，]/).map(name => name.trim()),
  ])
  const available = names.filter(name => !excluded.has(name) && !Object.hasOwn(rules, name))
  const numeric = source?.numericColumns && new Set(source.numericColumns)
  const categoryOnly = (value: string) => fields.categorical.options?.includes(value)
    && !fields.numeric.options?.includes(value)
  const entries = Object.entries(rules)
  function update(name: string, rule: Rule) {
    save({ ...rules, [name]: rule })
  }
  function remove(name: string) {
    const next = { ...rules }
    delete next[name]
    save(Object.keys(next).length ? next : undefined)
  }
  function add(name: string) {
    if (!name || excluded.has(name) || Object.hasOwn(rules, name)) return
    update(name, {})
    setDraft('')
  }

  return <section className="column-rules" aria-label={label}>
    <h4 className="rule-title">{label}</h4>
    <small>未单独设置的列沿用默认设置。</small>
    {entries.map(([name, rule]) => {
      const stale = excluded.has(name) || (names.length > 0 && !names.includes(name))
      const kind = numeric && !stale ? numeric.has(name) ? 'numeric' : 'categorical' : undefined
      const field = kind && fields[kind]
      const custom = rule?.formula !== undefined
      const incompatible = (kind === 'categorical' && (custom || rule?.scaling))
        || (field && rule?.fill && !field.options?.includes(rule.fill))
      return <div className="column-rule" key={name}>
        <div className="rule-heading"><strong>{name}</strong>
          <button className="remove-row" aria-label={`移除「${name}」的设置`} title="恢复默认设置" onClick={() => remove(name)}><Minus /></button>
        </div>
        {stale ? <small role="alert">这列已不在可用特征中，请移除设置或检查选列。</small> :
          !rule || typeof rule !== 'object' || incompatible ?
            <small role="alert">设置与列类型不符，请移除后重新选择。</small> : <>
            <label>缺失值
              <select aria-label={`${name} 的缺失值`} value={rule.fill ?? ''} onChange={event => {
                const next = { ...rule }
                if (categoryOnly(event.target.value)) {
                  update(name, { fill: event.target.value })
                  return
                }
                if (event.target.value) next.fill = event.target.value
                else delete next.fill
                update(name, next)
              }}>
                <option value="">默认{kind && field && ' · ' + field.optionLabels?.[String(params[kind] ?? field.default)]}</option>
                {field ? choices(field) : <>
                  <optgroup label="数值列">{choices(fields.numeric)}</optgroup>
                  <optgroup label="类别列">{choices(fields.categorical, fields.numeric.options)}</optgroup>
                </>}
              </select>
            </label>
            {kind !== 'categorical' && !categoryOnly(rule.fill ?? '') && <label>标准化
              <select aria-label={`${name} 的标准化`} value={custom ? 'custom' : rule.scaling ?? ''} onChange={event => {
                const next: Rule = rule.fill ? { fill: rule.fill } : {}
                if (event.target.value === 'custom') next.formula = defaultFormula
                else if (event.target.value) next.scaling = event.target.value
                update(name, next)
              }}>
                <option value="">默认 · {scalingOptions[scaling]}</option>
                {Object.entries(scalingOptions).map(([key, text]) => <option key={key} value={key}>{text}</option>)}
              </select>
            </label>}
            {custom && <input key={rule.formula} aria-label={`${name} 的标准化公式`} title={fields.formula.help}
              defaultValue={rule.formula} onBlur={event => {
                if (event.target.value !== rule.formula) update(name, { ...rule, formula: event.target.value })
              }} />}
          </>}
      </div>
    })}
    {pending || names.length ? <div className="rule-add"><Plus aria-hidden="true" /><select aria-label="添加列设置" value=""
      disabled={!available.length} onChange={event => add(event.target.value)}>
      <option value="" disabled>{pending ? '正在读取列名…' : available.length ? '选择要单独设置的列…' : '没有其他可选列'}</option>
      {available.map(name => <option key={name} value={name}>{name}</option>)}
    </select></div> : <div className="rule-manual">
      <input aria-label="按列设置的列名" placeholder="输入列名" value={draft} onChange={event => setDraft(event.target.value)}
        onKeyDown={event => { if (event.key === 'Enter' && !event.nativeEvent.isComposing) add(draft) }} />
      <button aria-label="添加列设置" disabled={!draft || excluded.has(draft) || Object.hasOwn(rules, draft)}
        onClick={() => add(draft)}><Plus />添加</button>
    </div>}
  </section>
}
