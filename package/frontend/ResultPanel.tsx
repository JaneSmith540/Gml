import { useEffect, useRef, useState } from 'react'
import { BrainCircuit, ChartNoAxesColumn, ChevronLeft, ChevronRight, History, Maximize2, Minimize2, Table2, X } from 'lucide-react'
import { ModelComparison, type Comparison } from './ModelComparison'
import { ResultActions } from './ResultActions'
import { ConfusionMatrix, type MatrixData } from './ConfusionMatrix'
import { ModelPreview, type ImportanceControls, type ModelInfo } from './ObjectPreview'
import { ColumnStats, defaultOverview } from './ColumnStats'
import type { Start } from './starter'
import type { ArtifactKind, SaveChoice } from './runtime'
import type { Workflow } from './workflow'
import './result.css'

type Value = string | number | boolean | null
type Location = { position: number; column?: string }
type MissingPage = {
  total: number
  filled: boolean
  items: (Location & { column: string; rowId?: Value; kind: string; filled?: Value })[]
}
type ResultTable = {
  key: string
  label: string
  total: number
  columns: string[]
  profiles: { dtype: string; nulls: number }[]
  rows: Value[][]
  rowIds?: Value[]
  missing?: MissingPage
  before?: { names: string[]; indices: number[]; rows: Value[][] }
}

export type RunResult = {
  objectId?: string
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
    model?: ModelInfo
    confusionMatrix?: MatrixData
    folds?: number
    fold?: number | null
    allowAllFolds?: boolean
  }
}

type Props = {
  workspace: Start
  graph: Workflow
  name: string
  picker?: React.ReactNode
  result: RunResult
  previewRequest: number
  importance: ImportanceControls
  busy: boolean
  onSave: (choice: SaveChoice) => Promise<string>
  onPage: (offset: number, fold?: number) => void
  onClose: () => void
}

function valueText(value: Value) {
  if (value === null) return '空值'
  return value === '' ? '""' : String(value)
}

function MissingTable({ page, busy, locate }: { page: MissingPage; busy: boolean; locate: (item: Location) => void }) {
  const ids = page.items.some(item => item.rowId !== undefined)
  return <table aria-label={page.filled ? '填补记录' : '缺失明细'} className="missing-items">
    <thead><tr>
      <th scope="col">表内行号</th>
      {ids && <th scope="col">原行号</th>}
      <th scope="col">列名</th><th scope="col">{page.filled ? '填补前' : '缺失类型'}</th>
      {page.filled && <th scope="col">填充值<small>缩放或编码前</small></th>}
      <th scope="col">定位</th>
    </tr></thead>
    <tbody>{page.items.map(item => <tr key={item.position + ':' + item.column}>
      <th scope="row">{item.position}</th>
      {ids && <td>{item.rowId}</td>}
      <td title={item.column}>{item.column}</td><td data-null="true">{item.kind}</td>
      {page.filled && <td className="fill-value">{item.filled === undefined ? '未填补' : valueText(item.filled)}</td>}
      <td><button disabled={busy} onClick={() => locate(item)}>看上下文<ChevronRight /></button></td>
    </tr>)}</tbody>
  </table>
}

function PreviewTable({ table, offset, focus, indices, compare }: {
  table: ResultTable; offset: number; focus?: Location; indices: number[]; compare: boolean
}) {
  const { columns, profiles, rows } = table
  const before = compare && table.before
  return <table aria-label={table.label}>
    <thead><tr>
      <th scope="col">表内行号</th>
      {table.rowIds && <th scope="col">原行号</th>}
      {indices.map(i =>
        <th scope="col" key={columns[i]} title={columns[i]}>
          {columns[i]}<small>{before ? before.names[before.indices[i]] + ' · 处理前 → 处理后'
            : profiles[i].dtype + ' · ' + profiles[i].nulls + ' 个缺失值'}</small>
        </th>)}
    </tr></thead>
    <tbody>
      {rows.map((row, i) => <tr key={i} data-located={offset + i + 1 === focus?.position}>
        <th scope="row">{offset + i + 1}</th>
        {table.rowIds && <td>{table.rowIds[i]}</td>}
        {indices.map(j => <td key={j} title={valueText(row[j])}
          data-column={columns[j] === focus?.column || table.before?.names[table.before.indices[j]] === focus?.column && !!focus?.column}
          data-null={row[j] === null || (row[j] === 'nan' && profiles[j].dtype.startsWith('Float'))}>
          {before && <span className="before-value">{valueText(before.rows[i][before.indices[j]])}</span>}
          {before && typeof row[j] === 'number' ? Number(row[j].toPrecision(7)) : valueText(row[j])}
        </td>)}
      </tr>)}
      {!rows.length && <tr><td colSpan={columns.length + (table.rowIds ? 2 : 1)}>本页没有数据</td></tr>}
    </tbody>
  </table>
}

function Names({ label, names }: { label: string; names: string[] }) {
  return <section className="result-names">
    <h2>{label} · {names.length}</h2>
    {names.map(name => <code key={name}>{name}</code>)}
  </section>
}

export function ResultPanel({ workspace, name, picker, graph, result, previewRequest, busy, importance, onSave, onPage, onClose }: Props) {
  const { target, executed, reused, offset, limit, preview } = result
  const { summary, stats, tables, columns, folds, allowAllFolds } = preview
  const fold = preview.fold ?? undefined
  const [expanded, expand] = useState(false)
  const [tab, switchTo] = useState<'preview' | 'compare' | 'log'>('preview')
  const [selected, select] = useState('')
  const [view, setView] = useState<'rows' | 'stats' | 'changes'>('rows')
  const [query, search] = useState('')
  const [overview, configure] = useState(defaultOverview)
  const [details, showDetails] = useState<boolean>()
  const [focus, locate] = useState<Location>()
  const lastMissingPage = useRef(0)
  const scroll = useRef<HTMLDivElement>(null)
  const table = tables.find(t => t.key === selected) ?? tables[0]
  const indices = table?.columns.flatMap((name, i) => name.toLowerCase().includes(query.trim().toLowerCase()) ? [i] : []) ?? []
  const missing = details ? table?.missing : undefined
  const profiling = table && !missing && view === 'stats'
  const total = missing?.total ?? table?.total ?? 0
  const count = missing?.items.length ?? table?.rows.length ?? 0
  const metrics = stats.length > 0 && <dl>{stats.map(({ label, value }) =>
    <div key={label}><dt>{table?.key === 'folds' && fold ? '整体' : ''}{label}</dt><dd title={valueText(value)}>
      {typeof value === 'number' && !Number.isInteger(value) ? Number(value.toPrecision(6)) : valueText(value)}
    </dd></div>)}</dl>
  useEffect(() => { select('') }, [target])
  useEffect(() => { switchTo('preview') }, [target, previewRequest])
  useEffect(() => {
    showDetails(false)
    configure(defaultOverview)
    setView('rows')
    search('')
    locate(undefined)
    lastMissingPage.current = 0
  }, [target, table?.key, fold])
  useEffect(() => {
    const panel = scroll.current
    if (!panel) return
    const row = panel.querySelector('tr[data-located=true]')
    if (row) {
      const cell = row.querySelector('td[data-column=true]') ?? row
      cell.scrollIntoView({ block: 'center', inline: 'nearest' })
    } else panel.scrollTop = 0
  }, [offset, fold, focus, !!missing, tab, view])

  function changePage(next: number, detail: boolean, location?: Location) {
    if (missing) lastMissingPage.current = offset
    showDetails(detail)
    locate(location)
    if (next !== offset) onPage(next, fold)
  }

  function jump(item: Location) {
    setView('rows')
    search('')
    changePage(Math.floor((item.position - 1) / limit) * limit, false, item)
  }

  function switchTable(key: string) {
    if (key === table.key) return
    select(key)
    // 两张切片可以不同长，切换时从第一行显示。
    if (offset) onPage(0, fold)
  }

  return <section className={'gml-result' + (expanded ? ' expanded' : '')} aria-label="运行结果" aria-busy={busy}>
    <div className="result-bar">
      {preview.model ? <BrainCircuit size={17} /> : <Table2 size={17} />}
      {tab === 'preview' && <span className="preview-kind">{preview.model ? '模型预览' : table ? '数据预览' : '运行结果'}</span>}
      {picker ?? <code title={target}>{name}</code>}
      <strong title={summary}>{tab === 'compare' ? '各模型整体指标' : summary}</strong>
      {result.comparison && <button aria-label="模型对比" disabled={busy} aria-pressed={tab === 'compare'}
        title={tab === 'compare' ? '返回结果' : '模型对比'}
        onClick={() => switchTo(tab === 'compare' ? 'preview' : 'compare')}>
        <ChartNoAxesColumn /><span>模型对比</span>
      </button>}
      {!result.objectId && <button aria-label="运行记录" disabled={busy} title={tab === 'log' ? '返回结果' : '查看运行记录'} aria-pressed={tab === 'log'}
        onClick={() => switchTo(tab === 'log' ? 'preview' : 'log')}>
        <History /><span>执行 {executed.length} · 复用 {reused.length}</span>
      </button>}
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
      {!profiling && (table || result.artifactKind) && <ResultActions key={JSON.stringify([target, table?.key, fold])}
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
          {tables.length === 1 ? null : tables.map(item => <button key={item.key} aria-pressed={table.key === item.key}
            disabled={busy} onClick={() => switchTable(item.key)}>{item.label}</button>)}
        </div>
        <div className="missing-switch">
          <button disabled={busy} aria-pressed={!missing && view === 'rows'} onClick={() => {
            setView('rows')
            if (missing) changePage(0, false)
          }}>{table.key === 'folds' ? table.label : '数据表'}</button>
          <button disabled={busy} aria-pressed={!missing && view === 'stats'} onClick={() => {
            setView('stats')
            if (missing) changePage(0, false)
          }}>列统计</button>
          {table.before && <button disabled={busy} aria-pressed={!missing && view === 'changes'} onClick={() => {
            setView('changes')
            if (missing) changePage(0, false)
          }}>处理前后</button>}
          {table.missing && <button disabled={busy} aria-pressed={!!missing} onClick={() => !missing && changePage(lastMissingPage.current, true)}>
            {table.missing.filled ? '填补记录' : '缺失明细'} · {table.missing.total}
          </button>}
        </div>
        {!missing && <input type="search" placeholder="搜索列名" aria-label="搜索列名" value={query} onChange={e => search(e.target.value)} />}
        {(missing || view !== 'stats') && <>
        <span aria-live="polite">{count ? `${offset + 1}–${offset + count}` : '0'} / {total} {missing ? '项' : '行'}</span>
        <button aria-label="上一页" disabled={busy || offset === 0} onClick={() => changePage(Math.max(0, offset - limit), !!missing)}>
          <ChevronLeft />
        </button>
        <button aria-label="下一页" disabled={busy || offset + limit >= total} onClick={() => changePage(offset + limit, !!missing)}>
          <ChevronRight />
        </button>
        {table.total > limit && <form className="row-jump" onSubmit={event => {
          event.preventDefault()
          jump({ position: Number(new FormData(event.currentTarget).get('position')) })
        }}>
          <input key={table.key + ':' + fold + ':' + focus?.position} name="position" aria-label="表内行号"
            type="number" min={1} max={table.total} required placeholder="行号" defaultValue={focus?.position} />
          <button disabled={busy}>定位</button>
        </form>}
        </>}
      </div>}
      {preview.model ? <ModelPreview key={target} model={preview.model} columns={columns ?? []} stats={stats} importance={importance} /> :
      profiling ? <ColumnStats key={JSON.stringify([target, table.key, fold])} result={result} table={table}
        settings={overview} configure={configure} workspace={workspace} indices={indices} busy={busy} onSave={onSave} /> :
      <div className="result-scroll" ref={scroll} key={`${target}.${table?.key}`}>
        {preview.confusionMatrix
          ? <ConfusionMatrix key={target} data={preview.confusionMatrix} folds={!!folds}>{metrics}</ConfusionMatrix>
          : metrics}
        {columns && <Names label="特征列" names={columns} />}
        {missing ? <MissingTable page={missing} busy={busy} locate={jump} /> :
          table && (!indices.length ? <p>没有匹配的列</p> :
            <PreviewTable table={table} indices={indices} offset={offset} focus={focus} compare={view === 'changes'} />)}
      </div>}
    </>}
  </section>
}
