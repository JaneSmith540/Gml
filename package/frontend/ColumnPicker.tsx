import { useEffect, useState } from 'react'
import { ChevronDown, Columns3, Minus, Plus, RefreshCw } from 'lucide-react'
import { send } from './runtime'
import type { Start } from './starter'
import { needsMultipleTargets, targetNames, targetValue, type ColumnResult } from './targets'
import type { Block, Param, Workflow } from './workflow'
import './column-picker.css'

type Request = { key: string; data?: ColumnResult | null; error?: string }
type Mode = 'multiple' | 'pairs' | 'targets'
export type ColumnInput = { mode: Mode; source: ColumnResult }

export function columnMode(block: Block, name: string, field: Param): Mode | undefined {
  if (field.kind === 'text' && ['exclude', 'probability_columns', 'text_columns'].includes(name)) return 'multiple'
  if (block.type === 'table.SelectColumns@1' && name === 'columns') return 'pairs'
}

export function useColumns(graph: Workflow, id: string, workspace: Start | undefined, busy: boolean) {
  const [request, setRequest] = useState<Request>()
  const block = graph.nodes[id]
  const file = block.type === 'dataset.File@1'
  const target = file ? id : block.inputs?.data
  const eligible = workspace && (!file || /\.[ct]sv$/i.test(String(block.params?.file)))
  const exporting = typeof target === 'string' && graph.nodes[target.split('.')[0]].type === 'table.Export@1'
  const inputs = file ? block.params?.file : Object.entries(graph.nodes)
    .filter(([key]) => key !== id)
    .map(([key, node]) => [key, node.type, node.inputs, node.params])
  const key = eligible && typeof target === 'string' && !exporting ? JSON.stringify([workspace, target, inputs]) : ''
  const current = request?.key === key ? request : undefined

  async function read(automatic: boolean) {
    const ticket = { key, data: automatic ? current?.data ?? undefined : undefined }
    setRequest(ticket)
    try {
      const data = await send<ColumnResult | null>(automatic ? 'column-hints' : 'columns', { workspace, graph, target })
      setRequest(old => old === ticket ? { key, data } : old)
    } catch (error) {
      setRequest(old => old === ticket ? { key, data: null, error: automatic ? undefined : (error as Error).message } : old)
    }
  }

  // 切换拼图或运行结束后重新检查缓存。普通编辑不执行上游，也不接受旧请求的结果。
  useEffect(() => {
    if (!key || busy) return
    const timer = setTimeout(() => void read(true), 100)
    return () => clearTimeout(timer)
  }, [key, busy])

  if (!eligible) return {}
  if (typeof target !== 'string') return { trigger: <small>接入数据表后可选列，也可以直接填写列名。</small> }
  if (exporting) return { trigger: <small>读取列名不会执行导出。请连接导出前的表或手填列名。</small> }
  if (current?.data === undefined) return { pending: true }
  const columns = current.data ?? undefined
  // 串联「处理特征」时，表头只能确定目标列。编码后的特征名要从上游运行结果读取。
  const needsFeatures = block.type === 'table.Prepare@1' && columns?.target !== undefined && !columns.columns.length
  if (columns && !needsFeatures) return {
    columns,
    trigger: file && <button title="刷新列名" aria-label="刷新列名" disabled={busy}
      onClick={() => void read(true)}><RefreshCw /></button>,
  }
  return {
    columns,
    trigger: <div className="column-reader">
      <button onClick={() => void read(false)} disabled={busy}>
        <Columns3 />{file ? '读取文件列名' : '运行上游，读取列名'}
      </button>
      {current.error && <small role="alert">{current.error}</small>}
    </div>,
  }
}

type SelectProps = {
  id: string; field: Param; value: string; save: (value: string) => void
  source?: ColumnResult; inherited?: string; locked: boolean; pending?: boolean; quantiles?: string[]
}

export function ColumnSelect({ id, field, value, save, source, inherited, locked, pending, quantiles }: SelectProps) {
  const [manual, setManual] = useState(false)
  const fixed = typeof source?.target === 'string' ? source.target : undefined
  const names = quantiles ?? (fixed === undefined ? source?.columns ?? [] : fixed ? [fixed] : [])
  const target = source ? fixed ?? source.defaultTarget ?? (names.includes('target') ? 'target' : '') : inherited
  const fallback = field.optionLabels?.[''] ?? (target ? target + '（自动）' : source ? '无目标列' : '自动')
  const initial = String(field.default ?? '')
  const options = new Set([initial, ...names])
  if (value) options.add(value)
  if (fixed && !value) options.delete(fixed)
  const missing = source && value && !names.includes(value) && !(quantiles && value === initial)
  // 手填入口用位置识别，避免与用户的真实列名冲突。
  return <>
    <select id={id} disabled={pending || (locked && !value)} value={value} onChange={e => {
      const select = e.currentTarget
      if (select.selectedIndex === options.size) setManual(true)
      else { setManual(false); save(select.value) }
    }}>
      {[...options].map(name => <option key={name} value={name}>
        {quantiles && name === initial ? '全部分位数' : name || fallback}
      </option>)}
      {!source && !locked && <option>手填列名…</option>}
    </select>
    {manual && !locked && <input autoFocus aria-label={'手填' + field.label} defaultValue={value}
      onKeyDown={e => {
        if (e.nativeEvent.isComposing) return
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') setManual(false)
      }}
      onBlur={e => {
        const name = e.currentTarget.value || initial
        setManual(false)
        if (name !== value) save(name)
      }} />}
    {fixed === '' ? <small role="alert">请先在上游特征拼图中设置目标列。</small>
      : missing && <small role="alert">输入中没有「{value}」，请检查已填列名。</small>}
  </>
}

type TargetProps = Omit<SelectProps, 'value' | 'save' | 'inherited' | 'quantiles'> & {
  value: unknown
  save: (value: unknown) => void
  inherited?: string | string[]
  train: boolean
  task: string
}

export function TargetSelect({ value, inherited, train, task, save, ...props }: TargetProps) {
  const { id, field, locked, source, pending } = props
  const fixed = source?.target ?? inherited
  const names = targetNames(locked ? fixed : value)
  const required = train && needsMultipleTargets(task)
  if ((train || locked) && !required && names.length < 2 && !Array.isArray(value)) {
    return <ColumnSelect {...props} inherited={typeof fixed === 'string' ? fixed : undefined}
      value={String(value ?? '')} save={save} />
  }

  const automatic = !train && source ? source.defaultTarget ?? (source.columns.includes('target') ? 'target' : '') : ''
  const mismatch = locked && !!value && JSON.stringify(value) !== JSON.stringify(fixed)
  let warning
  if (new Set(names).size !== names.length) warning = '目标列有重复，每列请只选一次。'
  else if (task === 'forecasting' && names.length > 1) {
    warning = locked ? '请在上游特征拼图中只选一个数值目标列。' : '时间序列预测只支持一个数值目标列。'
  } else if (train && !required && names.length > 1) warning = '已选多个目标列。请选择「多标签分类」或「多目标回归」，或只保留一列。'
  else if (required && names.length < 2) {
    const hint = task === 'multioutput' ? '选择至少两个数值目标列。' : '选择至少两个标签列，每列填 0、1 或布尔值。'
    warning = '请' + (locked ? '在上游特征拼图中' : '') + hint
  }
  const help = task === 'multioutput' ? '每个目标占一列，填写数值。' : '每个标签占一列，填 0、1 或布尔值。'
  return <>
    {locked ? <output id={id}>{names.join('、') || '未选择目标列'}</output> :
      pending ? <input id={id} disabled placeholder="正在读取列名…" /> :
      source ? <ColumnPicker mode="targets" label={field.label} source={source} value={value} save={save}
        automatic={automatic} /> :
      <textarea key={JSON.stringify(names)} id={id} defaultValue={names.join('\n')} rows={3}
        placeholder="每行填写一个目标列名" onBlur={e => {
          const next = e.currentTarget.value.split('\n').filter(Boolean)
          if (JSON.stringify(next) !== JSON.stringify(names)) save(targetValue(next))
        }} />}
    {mismatch && <small role="alert">已填的目标列与上游不同。
      <button onClick={() => save('')}>沿用上游目标列</button>
    </small>}
    {warning ? <small role="alert">{warning}</small> : train && !locked && <small>{help}</small>}
  </>
}

type Pair = [string, string]

function pairsOf(value: unknown, names: string[]): Pair[] | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return
  if (!Object.keys(value).length) return names.map(name => [name, name])
  if (Object.keys(value).length !== 1 || !('pairs' in value)) return
  const pairs = value.pairs
  if (Array.isArray(pairs) && pairs.every(pair => Array.isArray(pair) &&
    pair.length === 2 && pair.every(name => typeof name === 'string'))) return pairs
}

type Props = ColumnInput & {
  label?: string; value: unknown; save: (value: unknown) => void; exclude?: boolean; automatic?: string
}

export function ColumnPicker({ mode, source, label, value, save, exclude, automatic }: Props) {
  const [query, search] = useState('')
  const [limit, show] = useState(50)
  const rename = mode === 'pairs'
  const checklist = exclude || mode === 'targets'
  const names = source.columns
  const pairs = rename ? pairsOf(value, names) : []
  if (!pairs) return <small role="alert">请检查列名对的格式。填写 {'{}'} 可还原全部列。</small>

  // 同一原列可以导出多次，选列与改名按列名对的位置逐项编辑。
  const targets = mode === 'targets' ? targetNames(value) : undefined
  const text = targets ? targets.join('、') : String(value ?? '')
  const selected = new Set(rename ? pairs.map(([name]) => name) :
    targets ?? text.split(/[,，]/).map(name => name.trim()).filter(Boolean))
  const saveNames = (names: string[]) => save(targets ? targetValue(names) : names.join(', '))
  const available = new Set(names)
  const missing = [...selected].filter(name => name && !available.has(name))
  const duplicate = new Set(pairs.map(([, output]) => output)).size !== pairs.length
  const duplicateColumn = (index: number) => {
    const [name, output] = pairs[index]
    const used = new Set([...names, ...pairs.map(pair => pair[1])])
    let suffix = 2
    while (used.has(output + ' (' + suffix + ')')) suffix++
    const next = pairs.slice()
    next.splice(index + 1, 0, [name, output + ' (' + suffix + ')'])
    show(limit + 1)
    save({ pairs: next })
  }
  const rows: Pair[] = rename ? pairs.slice() : []
  for (const name of names) if (!rename || !selected.has(name)) rows.push([name, name])
  const needle = query.trim().toLowerCase()
  const filtered = rows.map(([name, output], i) => ({ name, output, i }))
    .filter(({ name, output }) => name.toLowerCase().includes(needle) || output.toLowerCase().includes(needle))

  const toggle = (name: string, index: number) => {
    if (rename) {
      const next = pairs.slice()
      if (index < next.length) next.splice(index, 1)
      else next.push([name, name])
      return save({ pairs: next })
    }
    if (selected.has(name)) selected.delete(name)
    else selected.add(name)
    saveNames([...selected])
  }

  const list = <div className="column-picker">
    {(rows.length > 6 || query) && <input type="search" aria-label="搜索列名" placeholder="搜索列名"
      value={query} onChange={e => { search(e.target.value); show(50) }} />}
    {rename && <div className="column-actions">
      <small>保留 {pairs.length} 列 · 点 ＋ 复制列</small>
      <button onClick={() => save({})}>还原全部</button>
    </div>}
    {missing.length > 0 && <small role="alert">输入中没有「{missing.join('」、「')}」
      {!rename && <button onClick={() => saveNames([...selected].filter(name => available.has(name)))}>移除缺失列</button>}
    </small>}
    {duplicate && <small role="alert">输出列名有重复，请为每列设置不同的名称。</small>}
    <div className="column-options">
      {filtered.slice(0, limit).map(({ name, output, i }) => {
        const active = selected.has(name)
        const unsupported = mode === 'multiple' && (name.trim() !== name || /[,，]/.test(name))
        const title = unsupported ? '请先改名，去掉逗号和首尾空格。' : name
        if (checklist) return <label key={name} className="column-option">
          <input type="checkbox" checked={active} disabled={unsupported} onChange={() => toggle(name, i)} />
          <span title={title}>{name}</span>
          {automatic && automatic === name && <small aria-hidden="true">默认</small>}
        </label>
        const last = rename && active && pairs.length === 1
        return <div key={i} className="column-option">
          <button aria-pressed={active} disabled={unsupported || last}
            title={last ? '请至少保留一列。' : unsupported ? title : (active ? '移除「' : '添加「') + name + '」'}
            onClick={() => toggle(name, i)}>
            {active ? <Minus aria-hidden="true" /> : <Plus aria-hidden="true" />}<span>{name}</span>
          </button>
          {rename && active && <input key={JSON.stringify([name, output])} defaultValue={output}
            aria-label={'输出列名 ' + name}
            onKeyDown={e => { if (e.key === 'Enter' && !e.nativeEvent.isComposing) e.currentTarget.blur() }}
            onBlur={e => {
              const nextName = e.target.value.trim() ? e.target.value : name
              e.target.value = nextName
              if (nextName === output) return
              const next = pairs.slice()
              next[i] = [name, nextName]
              save({ pairs: next })
            }} />}
          {rename && active && <button className="copy-column" aria-label={'复制列「' + output + '」'}
            title={'复制「' + output + '」为新列'} disabled={!available.has(name)}
            onClick={() => duplicateColumn(i)}><Plus /></button>}
        </div>
      })}
      {!filtered.length && <small>没有匹配的列</small>}
      {filtered.length > limit && <button onClick={() => show(limit + 50)}>显示更多列</button>}
    </div>
  </div>
  if (rename) return list
  const summary = text || (automatic ? `${automatic}（自动）` : '')
  return <details className="column-multi" name="column-picker" onKeyDown={event => {
    if (event.key !== 'Escape' || !event.currentTarget.open || event.nativeEvent.isComposing) return
    event.preventDefault()
    event.currentTarget.open = false
    event.currentTarget.querySelector('summary')?.focus()
  }}>
    <summary aria-label={label} aria-description={summary} title={summary}>
      <span className={summary ? undefined : 'placeholder'}>{summary || '选择列…'}</span>
      {checklist && selected.size > 1 && <strong>{selected.size} 列</strong>}
      <ChevronDown aria-hidden="true" />
    </summary>
    {list}
  </details>
}
