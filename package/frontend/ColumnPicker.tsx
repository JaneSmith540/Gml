import { useState } from 'react'
import { Check, Columns3, RefreshCw } from 'lucide-react'
import { send } from './runtime'
import type { Start } from './starter'
import type { Block, Param, Workflow } from './workflow'
import './column-picker.css'

type ColumnResult = { columns: string[]; target?: string; defaultTarget?: string }
type Request = { key: string; data?: ColumnResult; error?: string }
type Mode = 'multiple' | 'pairs'
export type ColumnInput = { mode: Mode; source: ColumnResult; pieceType: string }

export function columnMode(block: Block, name: string, field: Param): Mode | undefined {
  if (field.kind === 'text' && ['exclude', 'probability_columns', 'text_columns'].includes(name)) return 'multiple'
  if (block.type === 'table.SelectColumns@1' && name === 'columns') return 'pairs'
}

export function useColumns(graph: Workflow, id: string, workspace: Start | undefined, busy: boolean) {
  const [request, setRequest] = useState<Request>()
  const block = graph.nodes[id]
  const file = block.type === 'dataset.File@1'
  const target = file ? id : block.inputs?.data
  if (!workspace || (file && !/\.[ct]sv$/i.test(String(block.params?.file)))) return {}
  if (typeof target !== 'string') return { trigger: <small>接入数据表后可选列，也可以直接填写列名。</small> }
  if (graph.nodes[target.split('.')[0]].type === 'table.Export@1') {
    return { trigger: <small>读取列名不会执行导出。请连接导出前的表或手填列名。</small> }
  }

  // 同一份列名供多个参数使用。只改当前参数时保留候选项，改变上游时隔离迟到的响应。
  const inputs = file ? block.params?.file : Object.entries(graph.nodes)
    .filter(([key]) => key !== id)
    .map(([key, node]) => [key, node.type, node.inputs, node.params])
  const key = JSON.stringify([workspace, target, inputs])
  const current = request?.key === key ? request : undefined
  const pending = current && !current.error && !current.data
  async function read() {
    const ticket = { key }
    setRequest(ticket)
    try {
      const data = await send<ColumnResult>('columns', { workspace, graph, target })
      setRequest(old => old === ticket ? { key, data } : old)
    } catch (error) {
      setRequest(old => old === ticket ? { key, error: (error as Error).message } : old)
    }
  }

  return {
    columns: current?.data,
    trigger: <div className="column-reader">
      <button onClick={read} disabled={busy || pending}>
        {current?.data ? <RefreshCw /> : <Columns3 />}
        {pending ? '正在读取列名…' : current?.data ? '刷新列名' : file ? '读取文件列名' : '运行上游，读取列名'}
      </button>
      {current?.data && <small role="status">已读取 {current.data.columns.length} 列</small>}
      {current?.error && <small role="alert">{current.error}</small>}
    </div>,
  }
}

// 读取列名前只沿用明确配置的目标列，不为显示默认值执行上游。
export function inheritedTarget(graph: Workflow, id: string): string | undefined {
  let ref = graph.nodes[id].inputs?.data
  while (typeof ref === 'string') {
    const node = graph.nodes[ref.split('.')[0]]
    if (node.type !== 'table.Prepare@1' && node.type !== 'table.Split@1') return
    if (node.params?.target) return String(node.params.target)
    if (node.type === 'table.Split@1') return
    ref = node.inputs?.data
  }
}

type SelectProps = {
  id: string; field: Param; value: string; save: (value: string) => void
  source?: ColumnResult; inherited?: string
}

export function ColumnSelect({ id, field, value, save, source, inherited }: SelectProps) {
  const [manual, setManual] = useState(false)
  const fixed = source?.target
  const names = fixed === undefined ? source?.columns ?? [] : fixed ? [fixed] : []
  const target = source ? fixed ?? source.defaultTarget ?? (names.includes('target') ? 'target' : '') : inherited
  const fallback = field.optionLabels?.[''] ?? (target ? target + '（自动）' : source ? '无目标列' : '自动')
  const initial = String(field.default ?? '')
  const options = new Set([initial, ...names])
  if (value) options.add(value)
  const missing = source && value && !names.includes(value)
  // 手填入口用位置识别，避免与用户的真实列名冲突。
  return <>
    <select id={id} value={value} onChange={e => {
      const select = e.currentTarget
      if (select.selectedIndex === options.size) setManual(true)
      else { setManual(false); save(select.value) }
    }}>
      {[...options].map(name => <option key={name} value={name}>{name || fallback}</option>)}
      <option>手填列名…</option>
    </select>
    {manual && <input autoFocus aria-label={'手填' + field.label} defaultValue={value}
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
    {fixed === '' ? <small role="alert">请先在上游「处理特征」中设置目标列。</small>
      : missing && <small role="alert">输入中没有「{value}」，请检查已填列名。</small>}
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

type Props = ColumnInput & { value: unknown; save: (value: unknown) => void }

export function ColumnPicker({ mode, source, pieceType, value, save }: Props) {
  const [query, search] = useState('')
  const [limit, show] = useState(50)
  const rename = mode === 'pairs'
  if (source.target !== undefined && pieceType === 'table.Fit@1') {
    return <small>请在上游「处理特征」中设置要忽略的列。</small>
  }
  const names = source.columns
  const pairs = rename ? pairsOf(value, names) : []
  if (!pairs) return <small role="alert">请检查列名对的格式。填写 {'{}'} 可还原全部列。</small>

  // 同一原列可以导出多次，选列与改名按列名对的位置逐项编辑。
  const text = String(value ?? '')
  const selected = new Set(rename ? pairs.map(([name]) => name) :
    text.split(/[,，]/).map(name => name.trim()).filter(Boolean))
  const available = new Set(names)
  const missing = [...selected].filter(name => name && !available.has(name))
  const duplicate = new Set(pairs.map(([, output]) => output)).size !== pairs.length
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
    save([...selected].join(', '))
  }

  return <div className="column-picker">
    {(rows.length > 6 || query) && <input type="search" aria-label="搜索列名" placeholder="搜索列名"
      value={query} onChange={e => { search(e.target.value); show(50) }} />}
    {rename && <div className="column-actions">
      <small>保留 {pairs.length} 列 · 可修改输出列名</small>
      <button onClick={() => save({})}>还原全部</button>
    </div>}
    {missing.length > 0 && <small role="alert">输入中没有「{missing.join('」、「')}」，请检查已填列名。</small>}
    {duplicate && <small role="alert">输出列名有重复，请为每列设置不同的名称。</small>}
    <div className="column-options">
      {filtered.slice(0, limit).map(({ name, output, i }) => {
        const active = selected.has(name)
        const unsupported = mode === 'multiple' && (name.trim() !== name || /[,，]/.test(name))
        const last = rename && active && pairs.length === 1
        return <div key={i} className="column-option">
          <button aria-pressed={active} disabled={unsupported || last}
            title={unsupported ? '请先改名，去掉逗号和首尾空格。' : last ? '请至少保留一列。' : name}
            onClick={() => toggle(name, i)}>
            <Check aria-hidden="true" /><span>{name}</span>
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
        </div>
      })}
      {!filtered.length && <small>没有匹配的列</small>}
      {filtered.length > limit && <button onClick={() => show(limit + 50)}>显示更多列</button>}
    </div>
  </div>
}
