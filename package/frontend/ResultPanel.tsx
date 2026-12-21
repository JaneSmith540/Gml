import { useEffect, useRef, useState } from 'react'
import { ChartNoAxesColumn, ChevronLeft, ChevronRight, History, Maximize2, Minimize2, Table2, X } from 'lucide-react'
import { ModelComparison, type Comparison } from './ModelComparison'
import { ResultActions } from './ResultActions'
import type { ArtifactKind, SaveChoice } from './runtime'
import type { Workflow } from './workflow'
import './result.css'

type Value = string | number | boolean | null
type ResultTable = {
  key: string
  label: string
  total: number
  columns: string[]
  profiles: { dtype: string; nulls: number }[]
  rows: Value[][]
}

export type RunResult = {
  runId: string
  targets: string[]
  artifactKind: ArtifactKind | null
  comparison?: Comparison | null
  target: string
  executed: string[]
  reused: string[]
  offset: number
  limit: number
  preview: {
    summary: string
    stats: { label: string; value: Value }[]
    tables: ResultTable[]
    columns?: string[]
    folds?: number
    fold?: number | null
    allowAllFolds?: boolean
  }
}

type Props = {
  graph: Workflow
  name: string
  picker?: React.ReactNode
  result: RunResult
  busy: boolean
  onSave: (choice: SaveChoice) => Promise<string>
  onPage: (offset: number, fold?: number) => void
  onClose: () => void
}

function valueText(value: Value) {
  if (value === null) return '空值'
  return value === '' ? '""' : String(value)
}

function PreviewTable({ table, offset }: { table: ResultTable; offset: number }) {
  const { columns, profiles, rows } = table
  return <table aria-label={table.label}>
    <thead><tr>
      <th scope="col">序号</th>
      {columns.map((name, i) =>
        <th scope="col" key={name} title={name}>
          {name}<small>{profiles[i].dtype} · {profiles[i].nulls} 个空值</small>
        </th>)}
    </tr></thead>
    <tbody>
      {rows.map((row, i) => <tr key={i}>
        <th scope="row">{offset + i + 1}</th>
        {row.map((cell, j) => <td key={j} title={valueText(cell)} data-null={cell === null}>
          {valueText(cell)}
        </td>)}
      </tr>)}
      {!rows.length && <tr><td colSpan={columns.length + 1}>本页没有数据</td></tr>}
    </tbody>
  </table>
}

function Names({ label, names }: { label: string; names: string[] }) {
  return <section className="result-names">
    <h2>{label} · {names.length}</h2>
    {names.map(name => <code key={name}>{name}</code>)}
  </section>
}

export function ResultPanel({ name, picker, graph, result, busy, onSave, onPage, onClose }: Props) {
  const { target, executed, reused, offset, limit, preview } = result
  const { summary, stats, tables, columns, folds, allowAllFolds } = preview
  const fold = preview.fold ?? undefined
  const [expanded, expand] = useState(false)
  const [tab, switchTo] = useState<'preview' | 'compare' | 'log'>('preview')
  const [selected, select] = useState('')
  const scroll = useRef<HTMLDivElement>(null)
  const table = tables.find(t => t.key === selected) ?? tables[0]
  useEffect(() => {
    select('')
    switchTo('preview')
  }, [target])
  useEffect(() => {
    // 翻页时回到表头，保留宽表正在查看的列。
    if (scroll.current) scroll.current.scrollTop = 0
  }, [offset, fold])

  function switchTable(key: string) {
    if (key === table.key) return
    select(key)
    // 两张切片可以不同长，切换时从第一行显示。
    if (offset) onPage(0, fold)
  }

  return <section className={'gml-result' + (expanded ? ' expanded' : '')} aria-label="运行结果" aria-busy={busy}>
    <div className="result-bar">
      <Table2 size={17} />
      {picker ?? <code title={target}>{name}</code>}
      <strong title={summary}>{tab === 'compare' ? '各模型整体指标' : summary}</strong>
      {result.comparison && <button aria-label="模型对比" aria-pressed={tab === 'compare'}
        title={tab === 'compare' ? '返回结果' : '模型对比'}
        onClick={() => switchTo(tab === 'compare' ? 'preview' : 'compare')}>
        <ChartNoAxesColumn /><span>模型对比</span>
      </button>}
      <button aria-label="运行记录" title={tab === 'log' ? '返回结果' : '查看运行记录'} aria-pressed={tab === 'log'}
        onClick={() => switchTo(tab === 'log' ? 'preview' : 'log')}>
        <History /><span>执行 {executed.length} · 复用 {reused.length}</span>
      </button>
      <button aria-label={expanded ? '还原结果' : '最大化结果'} onClick={() => expand(!expanded)}>
        {expanded ? <Minimize2 /> : <Maximize2 />}
      </button>
      <button aria-label="关闭结果" disabled={busy} onClick={onClose}><X /></button>
    </div>
    {tab === 'compare' && result.comparison ? <div className="result-scroll" key="compare">
      <ModelComparison graph={graph} comparison={result.comparison} />
    </div> : tab === 'log' ? <div className="result-scroll" key="log">
      <Names label="本次执行" names={executed} />
      <Names label="复用结果" names={reused} />
    </div> : <>
      {(table || result.artifactKind) && <ResultActions key={JSON.stringify([target, table?.key, fold])}
        kind={result.artifactKind} table={table} fold={fold} busy={busy} onSave={onSave} />}
      {table && <div className="result-pages">
        {folds && folds > 1 && <select aria-label="预览折" title="仅切换预览，不修改划分参数"
          value={fold ?? ''} disabled={busy}
          onChange={event => onPage(0, event.target.value ? Number(event.target.value) : undefined)}>
          {allowAllFolds && <option value="">全部 {folds} 折</option>}
          {Array.from({ length: folds }, (_, i) =>
            <option key={i} value={i + 1}>第 {i + 1} 折</option>)}
        </select>}
        <div>
          {tables.length === 1 ? <strong>{table.label}</strong> : tables.map(item => <button key={item.key} aria-pressed={table.key === item.key}
            disabled={busy} onClick={() => switchTable(item.key)}>{item.label}</button>)}
        </div>
        <span aria-live="polite">{table.rows.length ? `${offset + 1}–${offset + table.rows.length}` : '0'} / {table.total} 行</span>
        <button aria-label="上一页" disabled={busy || offset === 0} onClick={() => onPage(Math.max(0, offset - limit), fold)}>
          <ChevronLeft />
        </button>
        <button aria-label="下一页" disabled={busy || offset + limit >= table.total} onClick={() => onPage(offset + limit, fold)}>
          <ChevronRight />
        </button>
      </div>}
      <div className="result-scroll" ref={scroll} key={`${target}.${table?.key}`}>
        {stats.length > 0 && <dl>{stats.map(({ label, value }) =>
          <div key={label}><dt>{table?.key === 'folds' && fold ? '整体' : ''}{label}</dt><dd title={valueText(value)}>
            {typeof value === 'number' && !Number.isInteger(value) ? Number(value.toPrecision(6)) : valueText(value)}
          </dd></div>)}</dl>}
        {columns && <Names label="特征列" names={columns} />}
        {table && <PreviewTable table={table} offset={offset} />}
      </div>
    </>}
  </section>
}
